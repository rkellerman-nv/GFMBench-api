# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Third-party URL notices for this file:
# - https://www.biorxiv.org/content/10.64898/2026.05.22.727141v1 (OpenSplice, Supplementary Table 4)
"""Fetch the OpenSplice v1 master table (Supplementary Table 4) and build the hg38-based task table.

    python -m gfmbench_api.utils.opensplice_data --root /path/to/gfmbench_data   # download + build
    python -m gfmbench_api.utils.opensplice_data --root ... --source ~/Downloads/supplements.zip

Source: https://doi.org/10.64898/2026.05.22.727141 (Supplementary Table 4)
Authors' instructions: https://github.com/lehner-lab/OpenSplice
"""
import argparse
import gzip
import hashlib
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen
import zipfile

ARTICLE = "https://www.biorxiv.org/content/10.64898/2026.05.22.727141v1"
SUPP = ARTICLE + ".supplementary-material"
NAME = "Supplementary_Table4.tsv"
# Known direct link of the v1 supplement ZIP (contains Supplementary_Table4.tsv); page scraping is the fallback.
KNOWN_URL = ("https://www.biorxiv.org/content/biorxiv/early/2026/05/23/2026.05.22.727141/"
             "DC6/embed/media-6.zip?download=true")
# The master table holds substitutions, 1/3/6/21-nt deletions and wild-type rows (882,382 records in v1).
EXPECTED_ROWS = 882_382
REQUIRED_COLUMNS = ("CHROM", "POS", "REF", "ALT", "exon_id", "mut_type", "region", "delta_psi", "se_psi")
TABLE_FILE = "opensplice.parquet"
TABLE4 = re.compile(r"(?:table|tbl|tab|st)[\W_]*s?0*4(?!\d)", re.I)
ERRORS = (OSError, HTTPException, ValueError, EOFError, zipfile.BadZipFile, RuntimeError)


class Links(HTMLParser):
    def __init__(self, base):
        super().__init__()
        self.base, self.links = base, {}
        self.anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.anchor = None
        for key in ("href", "data-href", "data-url", "src"):
            if not attrs.get(key):
                continue
            url = urljoin(self.base, attrs[key]).split("#")[0]
            host = urlsplit(url).hostname or ""
            if not (url.startswith("https://") and
                    (host == "biorxiv.org" or host.endswith(".biorxiv.org"))):
                continue
            self.links[url] = unquote(url) + " " + " ".join(filter(None, attrs.values()))
            if tag == "a":
                self.anchor = url

    def handle_data(self, data):
        if self.anchor:
            self.links[self.anchor] += " " + data

    def handle_endtag(self, tag):
        if tag == "a":
            self.anchor = None


def priority(label):
    if TABLE4.search(label):
        return 0
    if re.search(r"\.zip\b", label, re.I):
        return 1
    if re.search(r"\.tsv\b", label, re.I):
        return 2
    return 3


def fetch(url, referer=ARTICLE):
    req = Request(url, headers={"User-Agent": "OpenSplice-Table4/1.0 (Python urllib)",
                               "Referer": referer, "Accept-Encoding": "identity"})
    return urlopen(req, timeout=90)


def discover():
    seen = set()
    for page in (SUPP, ARTICLE + ".full", ARTICLE):
        try:
            with fetch(page) as response:
                parser = Links(response.geturl())
                parser.feed(response.read(12_000_000).decode("utf-8", "replace"))
                parser.close()
        except ERRORS as exc:
            print(f"{page}: {exc}", file=sys.stderr)
            if getattr(exc, "code", None) in (403, 429):
                return
            continue
        for url, label in sorted(parser.links.items(), key=lambda item: priority(item[1])):
            if url in seen or re.search(r"\.(pdf|png|jpg|xlsx?|docx?|pptx?)\b", url, re.I):
                continue
            if priority(label) < 3 or "/DC1/embed/media-" in url:
                seen.add(url)
                yield url


def retrieve(source, dest):
    if not source.startswith(("http://", "https://")):
        return Path(source).expanduser()
    print(f"Trying {source}", file=sys.stderr, flush=True)
    with fetch(source, SUPP) as response, dest.open("wb") as out:
        first = response.read(4096)
        if first.lstrip().startswith(b"<") or "text/html" in response.headers.get("Content-Type", ""):
            raise ValueError("received a web page instead of a data file")
        out.write(first)
        shutil.copyfileobj(response, out, 1024 * 1024)
        length = response.headers.get("Content-Length")
        if length and out.tell() != int(length):
            raise ValueError("incomplete HTTP response")
    return dest


def validate(stream, dest):
    header = stream.readline(1024 * 1024)
    fields = header.rstrip(b"\r\n").split(b"\t")
    missing = [c for c in REQUIRED_COLUMNS if c.encode() not in fields]
    if missing:
        raise ValueError(f"not the OpenSplice master table, header lacks {missing}")
    digest = hashlib.sha256(header)
    count = 0
    with dest.open("wb") as out:
        out.write(header)
        for line in stream:
            if line.strip():
                if line.count(b"\t") != len(fields) - 1:
                    raise ValueError(f"inconsistent columns at record {count+1:,}")
                count += 1
            out.write(line)
            digest.update(line)
    if count < 100_000:  # the smaller supplementary tables also share some column names
        raise ValueError(f"only {count:,} rows, the master table has ~{EXPECTED_ROWS:,}")
    return count, digest.hexdigest()


def unpack(path, dest):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist(), key=priority):
                if not member.lower().endswith((".tsv", ".tsv.gz", ".txt")):
                    continue
                try:
                    with archive.open(member) as stream:
                        if member.lower().endswith(".gz"):
                            with gzip.GzipFile(fileobj=stream) as data:
                                return validate(data, dest)
                        return validate(stream, dest)
                except ValueError as exc:
                    print(f"Skipped {member}: {exc}", file=sys.stderr)
        raise ValueError("no matching OpenSplice TSV in the ZIP")
    with path.open("rb") as stream:
        if stream.peek(2)[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=stream) as data:
                return validate(data, dest)
        return validate(stream, dest)


def _sources():
    seen = {KNOWN_URL}
    yield KNOWN_URL
    for url in discover():
        if url not in seen:
            yield url


def download_table(output, source=None):
    """Download (or unpack ``source``: URL / local TSV, TSV.gz, ZIP) and validate Table 4 into ``output``."""
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        checked = Path(tmp) / NAME
        for candidate in ([source] if source else _sources()):
            try:
                raw = retrieve(candidate, Path(tmp) / "response")
                rows, checksum = unpack(raw, checked)
            except ERRORS as exc:
                print(f"Failed: {exc}", file=sys.stderr)
                if getattr(exc, "code", None) in (403, 429):
                    break
                continue
            checked.replace(output)
            print(f"Saved {output.resolve()} ({rows:,} rows)\nSHA-256 {checksum}", flush=True)
            if rows != EXPECTED_ROWS:
                print(f"Note: {rows:,} rows, v1 has {EXPECTED_ROWS:,}.", file=sys.stderr)
            return output
    raise RuntimeError(f"Could not fetch OpenSplice Table 4. Open {SUPP} in a browser and rerun with "
                       "--source <direct link | TSV | TSV.gz | ZIP> (or place Supplementary_Table4.tsv next to the table).")


def build_task_table(tsv_path, genome_path, out_path):
    """Master table -> task table (substitutions only), with every REF checked against hg38.

    Columns: gene, exon_id, chrom, pos (1-based hg38, forward strand), ref, alt, delta_psi, delta_psi_se,
    dist_to_splice_site (nt to the nearest 3'SS / 5'SS window of the table's ``region`` annotation, 0 inside it;
    hg38 forward-strand coordinates, so it is strand independent). The sequence windows are cut from hg38
    by the task, the construct sequences of the table (``nt_seq``) are not used.
    """
    import numpy as np
    import pandas as pd
    from pyfaidx import Fasta

    cols = ["CHROM", "POS", "REF", "ALT", "exon_id", "mut_type", "region", "delta_psi", "se_psi"]
    df = pd.read_csv(tsv_path, sep="\t", usecols=cols, dtype={"POS": str}, low_memory=False)
    df = df[df["mut_type"].eq("sub") & df["delta_psi"].notna()]
    df = df[df["REF"].isin(list("ACGT")) & df["ALT"].isin(list("ACGT")) & df["POS"].str.fullmatch(r"\d+")].copy()
    df["pos"] = df["POS"].astype(np.int64)
    df = df.drop_duplicates(["exon_id", "pos", "ALT"])

    # distance to the nearest splice-site window (the table's own 3'SS / 5'SS regions, 0 inside), per exon
    dist = pd.Series(np.inf, index=df.index)
    has_ss = pd.Series(False, index=df.index)
    for region in ("3'SS", "5'SS"):
        win = df[df["region"].eq(region)].groupby("exon_id")["pos"].agg(["min", "max"])
        lo, hi = df["exon_id"].map(win["min"]), df["exon_id"].map(win["max"])
        has_ss |= lo.notna()
        d = np.maximum(np.maximum(lo - df["pos"], df["pos"] - hi), 0)
        dist = np.minimum(dist, d.fillna(np.inf))
    df["dist_to_splice_site"] = dist.where(has_ss, np.nan)

    genome = Fasta(str(genome_path), as_raw=True, sequence_always_upper=True)
    ref_hg38 = np.array([genome[c][p - 1] for c, p in zip(df["CHROM"], df["pos"])])
    bad = ref_hg38 != df["REF"].to_numpy()
    if bad.any():
        raise ValueError(f"{int(bad.sum()):,} of {len(df):,} OpenSplice substitutions disagree with hg38 "
                         f"({genome_path}); the table is hg38 / forward strand, check the genome build")

    out = pd.DataFrame({
        "gene": df["exon_id"].str.replace(r"_e\d+$", "", regex=True), "exon_id": df["exon_id"],
        "chrom": df["CHROM"], "pos": df["pos"], "ref": df["REF"], "alt": df["ALT"],
        "delta_psi": df["delta_psi"].astype(float), "delta_psi_se": df["se_psi"].astype(float),
        "dist_to_splice_site": df["dist_to_splice_site"]})
    out = out.sort_values(["exon_id", "pos", "alt"]).reset_index(drop=True)
    out_path = Path(out_path)
    tmp = out_path.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    print(f"Built {out_path} ({len(out):,} substitutions, {out['exon_id'].nunique():,} exons, hg38-verified)", flush=True)
    return out_path


def ensure_opensplice_table(data_dir, genome_path, source=None, force=False):
    """Make ``<data_dir>/opensplice.parquet`` exist: download Table 4 if needed, download hg38 if missing, build."""
    from gfmbench_api.utils.fileutils import ensure_reference_genome

    data_dir = Path(data_dir)
    table = data_dir / TABLE_FILE
    if table.exists() and not force:
        return table
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = data_dir / NAME
    if source or force or not raw.exists():
        download_table(raw, source)
    ensure_reference_genome(str(genome_path))
    return build_task_table(raw, genome_path, table)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="GFMBench data root (task dir and hg38 live below it)")
    parser.add_argument("--source", help="direct file URL or local TSV, TSV.gz or ZIP")
    parser.add_argument("--force", action="store_true", help="redownload and rebuild")
    args = parser.parse_args()
    root = args.root.expanduser()
    ensure_opensplice_table(root / "opensplice_transversion", root / "reference_genome" / "hg38.fa",
                            args.source, args.force)


if __name__ == "__main__":
    main()
