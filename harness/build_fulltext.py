"""
This script the whole HS '22 nomenclature as a hierarchical text file for the full-context comparison.
This is done because the hierarchical text (chapter -> heading -> subheadings with dashes takes about 180,000 tokens, whereas the flat full-path version would be ca. 285,000).
It builds it once and then loads it into the system prompt for each request
"""

#####IMPORTS
from pathlib import Path
import pandas as pd
############

# Paths
base_dir = Path(__file__).resolve().parent.parent
source = base_dir / "data/nomenclature_2022/hs_nomenclature_2022.xlsx"
notes = base_dir / "data/nomenclature_2022/hs_notes_2022.xlsx"
out = base_dir / "data/nomenclature_2022/GIR.md"

def build(with_notes: bool = True) -> str:
    """
    This function builds the hierarchical text: section notes -> chapter title ->
    notes -> heading -> subheadings.
    Parent groups are printed once, when they change.
    """
    hs6 = pd.read_excel(source, "HS6", dtype=str).fillna("")
    hs4 = pd.read_excel(source, "HS4", dtype=str).fillna("")
    ch = pd.read_excel(source, "Chapters", dtype=str).fillna("")
    notes = pd.read_excel(notes, dtype=str).fillna("") if with_notes else pd.DataFrame()
    # adding leading zeros 
    for df in (hs6, hs4, ch):
        df["Chapter"] = df["Chapter"].str.zfill(2)

    if with_notes:
        notes["Chapter"] = notes["Chapter"].where(notes["Chapter"] == "", notes["Chapter"].str.zfill(2))

    def note_lines(rows):
        """
        This nested function formats notes
        """
        return [f"{r["Note type"]} {r["Number"]}. {r["Text"]}" for _, r in rows.iterrows()]

    lines, current_section = [], None

    for _, c in ch.iterrows():
        # i get the section notes, printed once before the first chapter of each section
        if with_notes and c["Section"] != current_section:
            current_section = c["Section"]
            sec = notes[(notes["Scope"] == "Section") & (notes["Section"] == current_section)]
            lines.append(f"\n# Section {current_section}")
            lines += note_lines(sec)

        # I get the chapter title and chapter notes
        lines.append(f"\n## Chapter {c["Chapter"]}: {c["Title"]}")
        if with_notes:
            lines += note_lines(notes[(notes["Scope"] == "Chapter") & (notes["Chapter"] == c["Chapter"])])

        # I get every heading of the chapter, with its subheading
        for _, h in hs4[hs4["Chapter"] == c["Chapter"]].iterrows():
            lines.append(f"{h['HS4']} {h["Description"]}")
            last_group = None
            for _, s in hs6[hs6["HS4"] == h["HS4"]].iterrows():
                # Parent group line is only printed if it changes
                if s["Parent groups"] and s["Parent groups"] != last_group:
                    lines.append(f" {s["Parent groups"]}")
                    last_group = s["Parent groups"]
                lines.append(f" {s['HS6']} {s['Description']}")

    return '\n'.join(lines)

if __name__ == '__main__':
    text = build(with_notes=True)
    out.write_text(text, encoding="utf-8")
    print(f"Written {out.name}: {len(text):,} characters, about {len(text) // 4:,} tokens")
    