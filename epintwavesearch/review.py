"""Persist independent retrievals, review decisions, and waveform collections."""

import json
import sqlite3
from contextlib import contextmanager
from uuid import uuid4

from .index import identity
from .recording import digest


APPLICATION_ID = 0x45504952  # EPIR
SCHEMA_VERSION = 2
EXCLUDED, SAME_MORPHOLOGY = REVIEW_STATUSES = ("Excluded", "Same Morphology")


class Review:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.exam = None
        self.cache = None
        self._initialize()

    def _initialize(self):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            application = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if (application, version) == (APPLICATION_ID, SCHEMA_VERSION):
                return
            if application or version or db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                raise ValueError(f"Incompatible review database format at {self.path}. Specify a new database path.")
            db.execute(
                "CREATE TABLE exam(id TEXT PRIMARY KEY, active TEXT REFERENCES query(id))"
            )
            db.execute(
                "CREATE TABLE collection(id TEXT PRIMARY KEY, exam TEXT NOT NULL REFERENCES exam(id))"
            )
            db.execute(
                "CREATE TABLE query(id TEXT PRIMARY KEY, collection TEXT NOT NULL REFERENCES collection(id), "
                "seed TEXT NOT NULL, cache TEXT NOT NULL, loaded INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "CREATE TABLE event(id TEXT PRIMARY KEY, query TEXT NOT NULL REFERENCES query(id), "
                "rank INTEGER NOT NULL, accepted INTEGER NOT NULL DEFAULT 0 CHECK(accepted IN (0,1)), "
                "UNIQUE(query,rank))"
            )
            db.execute(
                "CREATE TABLE member(seq INTEGER PRIMARY KEY, event TEXT NOT NULL REFERENCES event(id), "
                "channel INTEGER NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL, "
                "UNIQUE(event, channel, start, stop))"
            )
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def open(self, record):
        spec = identity(record)
        protocol = spec["protocol"]
        # An index rebuild keeps the existing review when the user's settings match.
        settings = {
            key: protocol[key]
            for key in ("modality", "hz", "context", "patch", "notch_hz", "weights", "unit")
        }
        exam = digest([spec["file"], spec["leads"], settings])
        with self._db() as db:
            db.execute("INSERT INTO exam(id) VALUES (?) ON CONFLICT(id) DO NOTHING", (exam,))
        self.record = record
        self.exam = exam
        self.cache = digest(spec)
        return exam

    def _check_exam(self, exam):
        if self.exam is None or exam != self.exam:
            raise ValueError("The query belongs to a different file or exam configuration.")

    def _query(self, db, q):
        row = db.execute(
            "SELECT q.collection,q.seed,q.cache,q.loaded FROM query q "
            "JOIN collection c ON c.id=q.collection WHERE q.id=? AND c.exam=?",
            (q, self.exam),
        ).fetchone()
        if row is None:
            raise ValueError("The query belongs to a different file or exam configuration.")
        return row

    def save_page(self, exam, seed, cache, groups, *, existing=None):
        """Save a cumulative result prefix, creating a new query if no ID is given."""
        self._check_exam(exam)
        if cache != self.cache:
            raise ValueError("The query index does not match the open file or configuration.")
        seed_json = json.dumps(self.record.validate_waveform(*seed))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if existing is None:
                cid, q = uuid4().hex, uuid4().hex
                db.execute("INSERT INTO collection VALUES (?,?)", (cid, exam))
                db.execute(
                    "INSERT INTO query(id,collection,seed,cache) VALUES (?,?,?,?)",
                    (q, cid, seed_json, cache),
                )
            else:
                q = existing
                _, saved_seed, saved_cache, _ = self._query(db, q)
                if saved_seed != seed_json or saved_cache != cache:
                    raise ValueError("The example or index has changed. Start a new search.")

            self._save_groups(db, q, groups)
            db.execute("UPDATE query SET loaded=MAX(loaded,?) WHERE id=?", (len(groups), q))
            db.execute("UPDATE exam SET active=? WHERE id=?", (q, exam))
        return q

    @staticmethod
    def _save_groups(db, q, groups):
        for rank, group in enumerate(groups):
            eid = digest([q, group["id"]])
            inserted = db.execute(
                "INSERT INTO event(id,query,rank) VALUES (?,?,?) ON CONFLICT(id) DO NOTHING",
                (eid, q, rank),
            )
            if inserted.rowcount:
                db.executemany(
                    "INSERT INTO member(event,channel,start,stop) VALUES (?,?,?,?) "
                    "ON CONFLICT(event,channel,start,stop) DO NOTHING",
                    ((eid, *row[:3]) for row in group["evidence"]),
                )

    @staticmethod
    def _events(db, q):
        events = {}
        for eid, accepted, lead, start, stop in db.execute(
            "SELECT e.id,e.accepted,m.channel,m.start,m.stop FROM event e "
            "LEFT JOIN member m ON m.event=e.id WHERE e.query=? ORDER BY e.rank,m.seq",
            (q,),
        ):
            rows = events.setdefault(eid, (eid, REVIEW_STATUSES[accepted], []))[2]
            if lead is not None:
                rows.append([lead, start, stop])
        return list(events.values())

    def _details(self, db, q):
        cid, seed, cache, _ = self._query(db, q)
        return cid, json.loads(seed), cache, self._events(db, q)

    def history(self, exam):
        """Summarize searches in creation order, including empty results."""
        self._check_exam(exam)
        with self._db() as db:
            rows = db.execute(
                "SELECT q.id, q.collection, q.seed, count(e.id), coalesce(sum(e.accepted), 0) "
                "FROM query q JOIN collection c ON c.id=q.collection "
                "LEFT JOIN event e ON e.query=q.id WHERE c.exam=? "
                "GROUP BY q.rowid ORDER BY q.rowid", (exam,),
            )
            return [
                dict(query_id=q, collection_id=cid, number=number, seed=json.loads(seed),
                     event_count=count, selected_count=selected)
                for number, (q, cid, seed, count, selected) in enumerate(rows, 1)
            ]

    def activate(self, exam, query_id):
        """Switch the active search without changing any stored results."""
        self._check_exam(exam)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._query(db, query_id)
            db.execute("UPDATE exam SET active=? WHERE id=?", (query_id, exam))

    def current(self, exam):
        """Return (query ID, seed, cache, ranked candidates) for the active query."""
        self._check_exam(exam)
        with self._db() as db:
            db.execute("BEGIN")
            (q,) = db.execute("SELECT active FROM exam WHERE id=?", (exam,)).fetchone()
            if q is None:
                return None
            _, seed, cache, events = self._details(db, q)
            return q, seed, cache, events

    def details(self, q):
        """Return (collection ID, seed, cache, ranked candidates) for a query."""
        with self._db() as db:
            db.execute("BEGIN")
            return self._details(db, q)

    def loaded(self, q):
        with self._db() as db:
            return self._query(db, q)[3]

    def judge(self, eid, status):
        if status not in REVIEW_STATUSES:
            raise ValueError("Unknown review decision.")
        with self._db() as db:
            updated = db.execute(
                "UPDATE event SET accepted=? WHERE id=? AND query IN ("
                "SELECT q.id FROM query q JOIN collection c ON c.id=q.collection WHERE c.exam=?)",
                (int(status == SAME_MORPHOLOGY), eid, self.exam),
            )
            if not updated.rowcount:
                raise ValueError("The review decision belongs to a different file or exam configuration.")

    def collections(self, exam):
        """Return the collection IDs for the open exam in creation order."""
        self._check_exam(exam)
        with self._db() as db:
            return [
                cid for (cid,) in db.execute(
                    "SELECT id FROM collection WHERE exam=? ORDER BY rowid", (exam,)
                )
            ]

    def collection_members(self, cid):
        """Return unique seed and accepted waveforms as native sample coordinates."""
        with self._db() as db:
            db.execute("BEGIN")
            if db.execute(
                "SELECT 1 FROM collection WHERE id=? AND exam=?", (cid, self.exam)
            ).fetchone() is None:
                raise ValueError("The waveform collection belongs to a different file or exam configuration, or no longer exists.")
            coords = {
                tuple(json.loads(seed))
                for (seed,) in db.execute("SELECT seed FROM query WHERE collection=?", (cid,))
            }
            coords.update(db.execute(
                "SELECT m.channel,m.start,m.stop FROM member m JOIN event e ON e.id=m.event "
                "JOIN query q ON q.id=e.query WHERE q.collection=? AND e.accepted=1",
                (cid,),
            ))
            return [list(coord) for coord in sorted(coords)]

    def merge_collections(self, target, source):
        if target == source:
            raise ValueError("Select two different waveform collections.")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            (count,) = db.execute(
                "SELECT count(*) FROM collection WHERE exam=? AND id IN (?,?)",
                (self.exam, target, source),
            ).fetchone()
            if count != 2:
                raise ValueError("Only waveform collections in the current exam can be merged.")
            db.execute("UPDATE query SET collection=? WHERE collection=?", (target, source))
            db.execute("DELETE FROM collection WHERE id=?", (source,))
