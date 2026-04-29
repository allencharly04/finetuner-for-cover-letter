"""
Convert Job Agent output (job description + Groq-generated cover letter pairs)
into a JSONL file suitable for instruction fine-tuning.

Expected input: a SQLite DB or JSON dump from the Job Agent with fields like
  { "job_description": "...", "cover_letter": "...", "company": "...", "role": "..." }

Output: datasets/job_cover_letters.jsonl with {"prompt": "...", "response": "..."}
"""
import json
import argparse
import sqlite3
from pathlib import Path


INSTRUCTION_TEMPLATE = (
    "Write a professional cover letter in German for the following job posting. "
    "Keep it concise (under 300 words), specific to the role, and emphasize "
    "relevant technical skills.\n\n"
    "Job posting:\n{job}\n\n"
    "Company: {company}\nRole: {role}"
)


def from_sqlite(db_path: str, output_path: str, min_length: int = 50):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # Adjust table/column names to match your Job Agent schema
    rows = conn.execute(
        """SELECT job_description, cover_letter, company, role
           FROM jobs
           WHERE cover_letter IS NOT NULL AND length(cover_letter) > ?""",
        (min_length,),
    ).fetchall()

    written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for r in rows:
            prompt = INSTRUCTION_TEMPLATE.format(
                job=r["job_description"][:2000],  # cap to avoid massive prompts
                company=r["company"] or "Unknown",
                role=r["role"] or "Unknown",
            )
            example = {"prompt": prompt, "response": r["cover_letter"]}
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1
    conn.close()
    print(f"Wrote {written} examples to {output_path}")


def from_json(json_path: str, output_path: str, min_length: int = 50):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for r in data:
            if not r.get("cover_letter") or len(r["cover_letter"]) < min_length:
                continue
            prompt = INSTRUCTION_TEMPLATE.format(
                job=r.get("job_description", "")[:2000],
                company=r.get("company", "Unknown"),
                role=r.get("role", "Unknown"),
            )
            example = {"prompt": prompt, "response": r["cover_letter"]}
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} examples to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to Job Agent .db or .json")
    parser.add_argument("--output", default="datasets/job_cover_letters.jsonl")
    parser.add_argument("--min-length", type=int, default=50)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.input.endswith(".db"):
        from_sqlite(args.input, args.output, args.min_length)
    else:
        from_json(args.input, args.output, args.min_length)
