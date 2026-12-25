"""Meko context-layer client.

Live mode: MCP JSON-RPC over https://mcp.mekodata.ai/mcp with a Bearer
API key (MEKO_API_KEY). Offline mode: in-memory *governed* shared memory
exposing the same operations the agents use, so benchmarks and the
governance simulation run without a key.

Governed-memory semantics modelled offline (the "remember right, forget
right, correct what's wrong, abstain when unsure" layer):

- Every memory is a versioned entry: id, key (subject, e.g.
  "price:Aurora Pour-Over Coffee Set"), value, text, author agent,
  logical timestamp, status in {active, superseded, quarantined,
  expired, deleted}.
- memory_add with an existing key and a *different* value is a
  conflict: the new write is quarantined (never served) until a
  maintainer resolves it. Same key + same value is a no-op duplicate.
- memory_correct / memory_update explicitly supersedes the active
  version; the old version stays in the chain for audit but is never
  retrieved again. Because all agents read the one store, a correction
  propagates to every agent immediately.
- Entries may carry ttl_days; advance_clock() expires them. Expired,
  superseded, quarantined and deleted entries are excluded from
  search, so stale facts cannot leak back into a prompt.
- context_search reports an IDF-weighted match_quality per hit and a
  top-level agent_hint. answer() abstains (instead of fabricating)
  when the best match is weak, when a conflict on the matched key is
  quarantined, or when the only matching memory has expired.

Live-mode method names for update/delete/promote/self-learning follow
the tool names in the competition plan; they are UNVERIFIED against the
real MCP server until a key is available and must be checked then.
"""
import json
import math
import os
import re
import urllib.request

MEKO_MCP_URL = "https://mcp.mekodata.ai/mcp"

STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "is", "are", "what", "does",
    "do", "did", "for", "to", "in", "on", "any", "it", "its", "me",
    "please", "tell", "about",
}

# Below this IDF-weighted match quality, answer() refuses to guess.
ABSTAIN_THRESHOLD = 0.35


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _words(text: str):
    # Crude stemming (loves->love, costs->cost) so query/text word
    # forms match without an NLP dependency.
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class LocalMeko:
    """Offline governed shared memory (see module docstring)."""

    def __init__(self):
        self.entries = []        # list of dicts, insertion order
        self.conversations = []  # (role, text, agent)
        self.clock_days = 0      # logical clock for TTL/expiry
        self._seq = 0

    @property
    def memories(self):
        """Legacy view: (text, agent) for active entries."""
        return [(e["text"], e["agent"]) for e in self.entries
                if e["status"] == "active"]

    # -- writes ------------------------------------------------------
    def _new_entry(self, text, agent, key, value, status, ttl_days=None,
                   supersedes=None):
        self._seq += 1
        entry = dict(
            id=f"mem-{self._seq:04d}", key=key, value=value, text=text,
            agent=agent, status=status, version=1,
            created_day=self.clock_days, ttl_days=ttl_days,
            supersedes=supersedes,
        )
        if supersedes:
            prev = self._by_id(supersedes)
            if prev:
                entry["version"] = prev["version"] + 1
        self.entries.append(entry)
        return entry

    def _by_id(self, entry_id):
        for e in self.entries:
            if e["id"] == entry_id:
                return e
        return None

    def _active(self, key):
        for e in reversed(self.entries):
            if e["key"] == key and e["status"] == "active":
                return e
        return None

    def memory_add(self, text, agent="", key=None, value=None,
                   ttl_days=None):
        """Add a memory. Keyed writes are conflict-checked.

        Returns {ok, id, status} plus conflict=True when quarantined.
        Unkeyed writes (legacy callers) are plain active memories.
        """
        if key is not None:
            current = self._active(key)
            if current is not None:
                if current["value"] == value:
                    return {"ok": True, "id": current["id"],
                            "status": "duplicate"}
                entry = self._new_entry(text, agent, key, value,
                                        "quarantined", ttl_days)
                return {"ok": True, "id": entry["id"],
                        "status": "quarantined", "conflict": True,
                        "conflicts_with": current["id"]}
        entry = self._new_entry(text, agent, key, value, "active",
                                ttl_days)
        return {"ok": True, "id": entry["id"], "status": "active"}

    def memory_correct(self, key, text, value, agent="maintainer",
                       ttl_days=None):
        """Authoritative correction: supersede active version of key."""
        current = self._active(key)
        entry = self._new_entry(text, agent, key, value, "active",
                                ttl_days,
                                supersedes=current["id"] if current else None)
        if current:
            current["status"] = "superseded"
        return {"ok": True, "id": entry["id"], "status": "active",
                "superseded": current["id"] if current else None}

    def memory_update(self, entry_id, text, value=None, agent="maintainer"):
        """Supersede one entry by id (Meko memory_update analogue)."""
        old = self._by_id(entry_id)
        if old is None:
            return {"ok": False, "error": "not found"}
        return self.memory_correct(old["key"], text,
                                   old["value"] if value is None else value,
                                   agent=agent)

    def resolve_conflict(self, key, keep_id, agent="maintainer"):
        """Maintainer decision: keep_id becomes the active version."""
        keep = self._by_id(keep_id)
        if keep is None or keep["key"] != key:
            return {"ok": False, "error": "not found"}
        for e in self.entries:
            if e["key"] == key and e["id"] != keep_id and \
                    e["status"] in ("active", "quarantined"):
                e["status"] = "superseded"
        keep["status"] = "active"
        return {"ok": True, "id": keep_id, "status": "active"}

    def memory_delete(self, entry_id):
        entry = self._by_id(entry_id)
        if entry is None:
            return {"ok": False, "error": "not found"}
        entry["status"] = "deleted"
        return {"ok": True, "id": entry_id, "status": "deleted"}

    def advance_clock(self, days):
        """Move logical time forward; expire entries past their TTL."""
        self.clock_days += days
        expired = []
        for e in self.entries:
            if e["status"] == "active" and e["ttl_days"] is not None and \
                    self.clock_days - e["created_day"] >= e["ttl_days"]:
                e["status"] = "expired"
                expired.append(e["id"])
        return {"ok": True, "day": self.clock_days, "expired": expired}

    def history(self, key):
        """Full version chain for a key, oldest first (audit trail)."""
        return [dict(e) for e in self.entries if e["key"] == key]

    def conflicts(self):
        return [dict(e) for e in self.entries
                if e["status"] == "quarantined"]

    def conversation_add_message(self, role, text, agent=""):
        self.conversations.append((role, text, agent))
        return {"ok": True}

    # -- reads -------------------------------------------------------
    def _idf(self):
        docs = [set(_words(e["text"])) for e in self.entries
                if e["status"] == "active"]
        n = max(1, len(docs))
        df = {}
        for doc in docs:
            for w in doc:
                df[w] = df.get(w, 0) + 1
        # Unseen words get max idf: a query full of unknown distinctive
        # terms must score low, not ride on generic words like "price".
        return lambda w: math.log(1 + n / (1 + df.get(w, 0))) + (
            1.5 if w not in df else 0.0)

    def context_search(self, query, limit=5):
        """Search active memories only; report match quality + hints."""
        qwords = set(_words(query))
        idf = self._idf()
        denom = sum(idf(w) for w in qwords) or 1.0
        scored = []
        for e in self.entries:
            if e["status"] != "active":
                continue
            matched = qwords & set(_words(e["text"]))
            if matched:
                quality = sum(idf(w) for w in matched) / denom
                scored.append((quality, e))
        scored.sort(key=lambda s: -s[0])
        hits = [dict(text=e["text"], agent=e["agent"], id=e["id"],
                     key=e["key"], value=e["value"],
                     match_quality=round(q, 3))
                for q, e in scored[:limit]]
        best = hits[0]["match_quality"] if hits else 0.0
        hint = ("strong match" if best >= 0.6 else
                "weak match: verify before answering" if hits else
                "no matching memory: do not fabricate")
        return {"memory": hits, "match_quality": best, "agent_hint": hint,
                "tokens": _tokens(" ".join(h["text"] for h in hits))}

    def answer(self, query, threshold=ABSTAIN_THRESHOLD):
        """Answer from memory or abstain with a stated reason.

        This is the anti-fabrication gate: weak match, quarantined
        conflict on the matched key, or expired-only knowledge all
        produce an explicit abstention naming what is missing.
        """
        result = self.context_search(query, limit=3)
        hits = result["memory"]
        if not hits or result["match_quality"] < threshold:
            # Was there once knowledge that has since expired?
            qwords = set(_words(query))
            expired = [e for e in self.entries if e["status"] == "expired"
                       and qwords & set(_words(e["text"]))]
            reason = ("known fact expired; needs refresh"
                      if expired else "no memory covers this")
            return {"abstained": True, "reason": reason,
                    "match_quality": result["match_quality"],
                    "missing": query}
        top = hits[0]
        pending = [e for e in self.entries
                   if e["status"] == "quarantined"
                   and e["key"] is not None and e["key"] == top["key"]]
        if pending:
            return {"abstained": True,
                    "reason": "conflicting writes quarantined; "
                              "maintainer resolution pending",
                    "match_quality": result["match_quality"],
                    "conflict_ids": [e["id"] for e in pending],
                    "missing": query}
        return {"abstained": False, "text": top["text"],
                "value": top["value"], "memory_id": top["id"],
                "match_quality": result["match_quality"]}



class LiveMeko:
    """Real Meko Cloud via MCP (Streamable HTTP, verified 2026-12-23).

    Auth: MEKO_API_KEY env (judges / public repo), or Muse Secure
    Vault surrogate for custom.meko when the env var is absent (local
    only; the surrogate helper is not part of the repo).
    Every tool needs conversation_id; writes need a real conversation
    from conversation_create, reads accept a fresh 32-hex id. All calls
    carry datapack_id once known (MEKO_DATAPACK_ID or datapack_list).
    """

    def __init__(self, api_key=None, datapack_id=None, agent_id="crew"):
        self.api_key = api_key or os.environ.get("MEKO_API_KEY")
        self.datapack_id = datapack_id or os.environ.get("MEKO_DATAPACK_ID")
        self.agent_id = agent_id
        self._id = 0
        self._session = None
        self._protocol = "2025-06-18"
        self.conversation_id = None
        self._init()

    # -- transport ---------------------------------------------------
    def _post(self, body):
        req = urllib.request.Request(MEKO_MCP_URL,
                                     data=json.dumps(body).encode(),
                                     headers={
                                         "Content-Type": "application/json",
                                         "Accept": "application/json, "
                                                   "text/event-stream",
                                         "MCP-Protocol-Version": self._protocol,
                                         **({"Mcp-Session-Id": self._session}
                                            if self._session else {}),
                                     }, method="POST")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        else:  # Muse vault surrogate (never a real key in this process)
            import sys
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import add_surrogate_to_request
            add_surrogate_to_request(req, "custom.meko",
                                     allowed_hosts=["mcp.mekodata.ai"])
        with urllib.request.urlopen(req, timeout=45) as resp:
            if resp.headers.get("Mcp-Session-Id"):
                self._session = resp.headers["Mcp-Session-Id"]
            if resp.status == 202:
                return None
            ctype = resp.headers.get_content_type()
            if ctype == "application/json":
                return json.loads(resp.read())
            data = []
            while True:  # text/event-stream
                line = resp.readline()
                if not line:
                    raise RuntimeError("MCP stream ended without result")
                line = line.rstrip(b"\r\n")
                if line.startswith(b"data:"):
                    data.append(line[5:].lstrip(b" "))
                elif not line and data:
                    msg = json.loads(b"\n".join(data)); data.clear()
                    if msg.get("id") == body.get("id"):
                        return msg

    def _rpc(self, method, params, notification=False):
        self._id += 1
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            body["id"] = self._id
        msg = self._post(body)
        if notification:
            return None
        if "error" in msg:
            raise RuntimeError(f"MCP error: {msg['error']}")
        return msg["result"]

    def _init(self):
        result = self._rpc("initialize", {
            "protocolVersion": self._protocol, "capabilities": {},
            "clientInfo": {"name": "never-pay-twice", "version": "0.2"}})
        self._protocol = result.get("protocolVersion", self._protocol)
        self._rpc("notifications/initialized", {}, notification=True)

    def call(self, tool, arguments=None):
        """tools/call; returns parsed JSON payload of the text content."""
        args = dict(arguments or {})
        if self.datapack_id and "datapack_id" not in args:
            args["datapack_id"] = self.datapack_id
        result = self._rpc("tools/call", {"name": tool, "arguments": args})
        text = "".join(c.get("text", "") for c in result.get("content", [])
                       if c.get("type") == "text")
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            return {"text": text, "isError": result.get("isError", False)}

    def _cid(self):
        if not self.conversation_id:
            import uuid
            self.conversation_id = uuid.uuid4().hex
        return self.conversation_id

    # -- datapack / conversation --------------------------------------
    def datapacks(self):
        return self.call("datapack_list", {"conversation_id": self._cid()})

    def ensure_datapack(self, name="never-pay-twice"):
        packs = self.datapacks()
        if isinstance(packs, list) and packs:
            self.datapack_id = packs[0].get("datapack_id") or packs[0].get("id")
            return packs[0]
        created = self.call("datapack_create",
                            {"name": name, "conversation_id": self._cid()})
        if isinstance(created, dict) and created.get("datapack_id"):
            self.datapack_id = created["datapack_id"]
        return created

    def start_conversation(self, title="crew session", agent_id=None):
        out = self.call("conversation_create",
                        {"title": title,
                         "agent_id": agent_id or self.agent_id})
        if isinstance(out, dict):
            self.conversation_id = (out.get("conversation_id")
                                    or out.get("id") or self.conversation_id)
        return out

    # -- memory --------------------------------------------------------
    def memory_add(self, text, agent="", key=None, value=None,
                   ttl_days=None):
        args = {"text": text, "conversation_id": self._cid(),
                "agent_id": agent or self.agent_id}
        meta = {k: v for k, v in (("key", key), ("value", value),
                                  ("ttl_days", ttl_days)) if v is not None}
        if meta:
            # Live server schema: metadata is a string (verified 2026-12-25).
            args["metadata"] = json.dumps(meta)
        return self.call("memory_add", args)

    def memory_search(self, query, limit=5, agent=""):
        return self.call("memory_search",
                         {"query": query, "conversation_id": self._cid(),
                          "agent_id": agent or self.agent_id,
                          "limit": limit})

    def memory_update(self, entry_id, text, value=None, agent="maintainer"):
        return self.call("memory_update",
                         {"memory_id": entry_id, "text": text,
                          "conversation_id": self._cid(),
                          "agent_id": agent})

    def memory_delete(self, entry_id):
        return self.call("memory_delete_by_id",
                         {"memory_id": entry_id,
                          "conversation_id": self._cid(),
                          "agent_id": self.agent_id})

    def memory_promote(self, entry_ids):
        if isinstance(entry_ids, str):
            entry_ids = [entry_ids]
        return self.call("memory_promote",
                         {"memory_ids": entry_ids,
                          "conversation_id": self._cid(),
                          "agent_id": self.agent_id})

    def conversation_add_message(self, role, text, agent=""):
        # Meko capture shape is input/output turns, not role/content.
        return self.call("conversation_add_message",
                         {"conversation_id": self._cid(),
                          "input": text if role == "user" else "",
                          "output": text if role != "user" else "",
                          "agent_id": agent or self.agent_id})

    def context_search(self, query, limit=5):
        raw = self.call("context_search",
                        {"query": query, "conversation_id": self._cid(),
                         "agent_id": self.agent_id, "limit": limit})
        return {"raw": raw, "tokens": _tokens(json.dumps(raw))}

    # -- self-learning ---------------------------------------------------
    def selflearning_status(self):
        return self.call("selflearning_status",
                         {"conversation_id": self._cid()})

    def selflearning_shortfalls(self, todo_id):
        return self.call("selflearning_shortfalls",
                         {"todo_id": todo_id,
                          "conversation_id": self._cid()})

    def selflearning_verify(self, log_id=None, test_prompt_id=None):
        args = {"conversation_id": self._cid()}
        if log_id:
            args["log_id"] = log_id
        if test_prompt_id:
            args["test_prompt_id"] = test_prompt_id
        return self.call("selflearning_verify", args)


def make_client(live=False):
    return LiveMeko() if live else LocalMeko()
