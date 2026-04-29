"""
Dataset collector — append training pairs one at a time via the UI.

Stores to a JSONL file that the trainer reads directly. Also maintains
a sidecar metadata file for edit/delete operations and stats.
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict


# Template that gets dumped into the "Job description" text box on demand.
# Keeping the section headers stable is the single most important thing for
# training quality — the model learns to expect these.
JOB_DESCRIPTION_TEMPLATE = """Company: [company name + 1-line what they do, e.g. "B2B SaaS for manufacturing"]
Role: [exact title from posting]

Responsibilities:
- [what the person will actually do, 2-4 bullets]
-
-

Requirements:
- [must-haves: degree, languages, tech stack]
-
-

Nice to have:
- [preferred but not required]
-

What they offer:
- [distinctive perks / working style — skip generic fruit-basket stuff]
-"""


@dataclass
class Pair:
    job_description: str
    cover_letter: str
    company: str
    role: str
    created_at: str
    pair_id: str  # hash of job_description, for dedup


def _hash_job(job_description: str) -> str:
    """Hash of normalized job text — for duplicate detection."""
    normalized = " ".join(job_description.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


class Collector:
    def __init__(self, dataset_path: Path):
        self.dataset_path = Path(dataset_path)
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> list[Pair]:
        """Load every pair currently saved."""
        if not self.dataset_path.exists():
            return []
        pairs = []
        with open(self.dataset_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # File stores in training format; reconstruct for display
                pairs.append(Pair(
                    job_description=obj["_job_description"],
                    cover_letter=obj["response"],
                    company=obj.get("_company", ""),
                    role=obj.get("_role", ""),
                    created_at=obj.get("_created_at", ""),
                    pair_id=obj.get("_pair_id", ""),
                ))
        return pairs

    def is_duplicate(self, job_description: str) -> Pair | None:
        """Return the existing pair if this job description was already saved."""
        target_hash = _hash_job(job_description)
        for p in self.load_all():
            if p.pair_id == target_hash:
                return p
        return None

    def add(
        self,
        job_description: str,
        cover_letter: str,
        company: str,
        role: str,
    ) -> Pair:
        """Append a new pair to the dataset file."""
        pair = Pair(
            job_description=job_description.strip(),
            cover_letter=cover_letter.strip(),
            company=company.strip(),
            role=role.strip(),
            created_at=datetime.now().isoformat(),
            pair_id=_hash_job(job_description),
        )
        # Training-format fields (prompt / response) + metadata for edits
        record = {
            "prompt": self._build_prompt(pair),
            "response": pair.cover_letter,
            "_job_description": pair.job_description,
            "_company": pair.company,
            "_role": pair.role,
            "_created_at": pair.created_at,
            "_pair_id": pair.pair_id,
        }
        with open(self.dataset_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return pair

    def delete(self, pair_id: str) -> bool:
        """Remove a pair by its id. Rewrites the file."""
        pairs = self.load_all()
        remaining = [p for p in pairs if p.pair_id != pair_id]
        if len(remaining) == len(pairs):
            return False
        # Rewrite the whole file
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            for p in remaining:
                record = {
                    "prompt": self._build_prompt(p),
                    "response": p.cover_letter,
                    "_job_description": p.job_description,
                    "_company": p.company,
                    "_role": p.role,
                    "_created_at": p.created_at,
                    "_pair_id": p.pair_id,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True

    def stats(self) -> dict:
        pairs = self.load_all()
        if not pairs:
            return {
                "count": 0, "unique_companies": 0,
                "avg_cover_chars": 0, "avg_job_chars": 0,
                "readiness": "empty",
            }
        avg_cover = sum(len(p.cover_letter) for p in pairs) / len(pairs)
        avg_job = sum(len(p.job_description) for p in pairs) / len(pairs)
        companies = {p.company.lower().strip() for p in pairs if p.company}

        count = len(pairs)
        if count < 20:
            readiness = "too few — aim for at least 50"
        elif count < 50:
            readiness = "getting there — 50 is the minimum for decent results"
        elif count < 100:
            readiness = "trainable — results will improve past 100"
        else:
            readiness = "good — plenty of data to train on"

        return {
            "count": count,
            "unique_companies": len(companies),
            "avg_cover_chars": int(avg_cover),
            "avg_job_chars": int(avg_job),
            "readiness": readiness,
        }

    @staticmethod
    def _build_prompt(pair: Pair) -> str:
        """The exact prompt format the model will see during training."""
        return (
            "Write a professional cover letter in German for the following job "
            "posting. Keep it concise (under 300 words), specific to the role, "
            "and emphasize relevant technical skills.\n\n"
            f"Job posting:\n{pair.job_description}\n\n"
            f"Company: {pair.company or 'Unknown'}\n"
            f"Role: {pair.role or 'Unknown'}"
        )


if __name__ == "__main__":
    # Self-test
    import tempfile
    tmp = Path(tempfile.mktemp(suffix=".jsonl"))
    c = Collector(tmp)

    c.add(
        job_description="Company: TechCorp\nRole: ML Engineer\nRequirements: Python, PyTorch",
        cover_letter="Sehr geehrte Damen und Herren, ich bewerbe mich hiermit auf die Stelle...",
        company="TechCorp",
        role="ML Engineer",
    )
    c.add(
        job_description="Company: DataInc\nRole: Werkstudent\nRequirements: SQL, Python",
        cover_letter="Sehr geehrte Damen und Herren, mit großem Interesse...",
        company="DataInc",
        role="Werkstudent",
    )

    print("Stats:", c.stats())
    print("Pairs:", len(c.load_all()))
    dup = c.is_duplicate("Company: TechCorp\nRole: ML Engineer\nRequirements: Python, PyTorch")
    print("Dup check:", dup.company if dup else "none")

    tmp.unlink()
    print("OK")
