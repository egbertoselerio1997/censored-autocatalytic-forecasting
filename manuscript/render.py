"""Recompute the article basis, compile LaTeX and verify the actual rendered forecast tables."""

from zipfile import ZipFile, ZIP_DEFLATED
import re
import argparse
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from .make_figures import ARTICLE,FIGURES,PAPER,run as regenerate,table_rows


def compact(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC",s)).replace("\u2212","-")


def run(engine=None):
    regenerate()
    requested=engine
    engine=shutil.which(engine or "tectonic") or (not requested and shutil.which("pdflatex"))
    if not engine and requested:
        raise FileNotFoundError(f"Tectonic executable not found: {requested}")
    if not engine:
        local=Path(sys.executable).with_name("tectonic.exe")
        if not local.is_file(): raise FileNotFoundError("Install Tectonic and put it on PATH")
        engine=str(local)
    with tempfile.TemporaryDirectory() as work:
        if Path(engine).stem.lower()=="pdflatex":
            for iteration in range(3):
                subprocess.run([engine,"-halt-on-error","-interaction=batchmode",f"-output-directory={work}",ARTICLE.name],
                               cwd=PAPER,check=True)
                if iteration==0 and (PAPER/"references.bib").exists():
                    shutil.copyfile(PAPER/"references.bib",Path(work)/"references.bib")
                    subprocess.run(["bibtex","manuscript"],cwd=work,check=True)
        else:
            subprocess.run([str(Path(engine).resolve()),"-X","compile",ARTICLE.name,"--keep-logs","--outdir",work],
                           cwd=PAPER,check=True)
        path=Path(work)/"manuscript.pdf"
        log=path.with_suffix(".log").read_text(encoding="utf-8",errors="replace")
        for issue in ("There were undefined references","There were undefined citations","multiply defined",
                      "Overfull \\hbox","Overfull \\vbox"):
            if issue in log: raise ValueError(f"Unresolved LaTeX layout or reference issue: {issue}")
        pdf=PdfReader(path)
        pages=[page.extract_text() for page in pdf.pages]
        text=compact("\n".join(pages))
        if any(len(s.strip())<40 for s in pages) or "??" in text or "Preprintsubmitted" in text:
            raise ValueError("Unresolved references, empty page or unwanted template footer")
        counts={}
        for tag,rows in table_rows().items():
            counts[tag]=0
            for line in rows:
                match=compact(line.removesuffix(r"\\").replace("&","").replace("--","\u2013"))
                if match not in text: raise ValueError(f"Rendered row mismatch in {tag}: {line}")
                counts[tag]+=1
        if counts != {"panel":13,"volume":13,"paired":8,"subsets":8,"restrictions":4,"distribution":4}:
            raise ValueError(f"Incomplete tables: {counts}")
        for title in ("Abstract","Materials and methods","Results and discussion","Conclusions","References"):
            if compact(title) not in text: raise ValueError(f"Missing section in render: {title}")
        pdf.stream.close()
        dest=PAPER/"manuscript.pdf"
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,dest)
        shutil.copyfile(path,PAPER/"rendered"/"manuscript.pdf")
        with ZipFile(PAPER/"manuscript_bundle.zip","w",compression=ZIP_DEFLATED) as bundle:
            bundle.write(ARTICLE, ARTICLE.name)
            bundle.write(PAPER/"references.bib","references.bib")
            for name in FIGURES:
                figure=PAPER/f"{name}.pdf"
                bundle.write(figure,figure.relative_to(PAPER))
        print(f"Verified {len(pages)} pages, {len(FIGURES)} vector figures and {sum(counts.values())} evidence rows: {dest}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",help="Tectonic or pdfLaTeX executable")
    run(parser.parse_args().engine)
