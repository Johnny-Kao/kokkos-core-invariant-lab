"""Paired compiler-only measurement of unmodified downstream translation units."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

root = Path.cwd()
upstream = root / "kokkos-source"
install = root / "install"
evidence = root / "evidence"
evidence.mkdir(exist_ok=True)
db = json.loads((root / "build/kernels/compile_commands.json").read_text())
examples = ("KokkosBlas1_wiki_axpy.cpp", "KokkosSparse_wiki_spmv.cpp",
            "KokkosSparse_wiki_spgemm.cpp")
chosen = []
for name in examples:
    matches = [x for x in db if Path(x["file"]).name == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one actual upstream compile command for {name}, got {len(matches)}")
    chosen.append((name, matches[0]))
# Include an actual explicit template instantiation, when configured.
eti = sorted((x for x in db if "generated_specializations_cpp" in x["file"]
              and "spmv" in x["file"].lower()), key=lambda x: x["file"])
if eti:
    chosen.append(("ETI:" + Path(eti[0]["file"]).name, eti[0]))
else:
    print("ETI_NOT_AVAILABLE: no generated spmv compile command; example evidence only", flush=True)
(evidence / "selected-commands.json").write_text(json.dumps(chosen, indent=2))
for name, entry in chosen:
    print("SELECTED", name, entry["file"], flush=True)

headers = ("core/src/View/Kokkos_ViewTraits.hpp", "core/src/Kokkos_View.hpp")
def switch(variant):
    subprocess.run(["git","-C",str(upstream),"restore",*headers],check=True)
    if variant == "extents":
        subprocess.run([sys.executable,"research/fixme-leverage/f01_transform.py"],check=True)
    for path in headers:
        src = upstream / path
        found = list(install.rglob(src.name))
        if len(found) != 1:
            raise RuntimeError(f"Header count for {src.name}: {len(found)}")
        found[0].write_bytes(src.read_bytes())

samples = {}
# Fixed order across rounds controls for warm caches and order effects.
for round_index, order in enumerate((("baseline","extents"),("extents","baseline"))):
    for variant in order:
        switch(variant)
        for i,(name, entry) in enumerate(chosen):
            args = entry.get("arguments") or shlex.split(entry["command"])
            directory = Path(entry["directory"])
            out_idx = args.index("-o") + 1
            obj = Path(args[out_idx])
            if not obj.is_absolute():
                obj = directory / obj
            obj.parent.mkdir(parents=True, exist_ok=True)
            obj.unlink(missing_ok=True)
            prefix = evidence / f"{round_index}-{variant}-{i}"
            stamp = prefix.with_suffix(".time")
            log = prefix.with_suffix(".log")
            with log.open("w") as f:
                result = subprocess.run(["/usr/bin/time","-f","%e %U %S %M","-o",str(stamp),*args],
                                        cwd=directory, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                print(log.read_text()[-16000:],flush=True)
                raise RuntimeError(f"compile failed: {name} {variant}")
            wall,user,system,rss = map(float,stamp.read_text().split())
            data = obj.read_bytes()
            # Both emitted symbols and object size are observations, not source instantiation counts.
            nm = subprocess.run(["nm","-C","--defined-only",str(obj)],check=True,capture_output=True,text=True).stdout
            symbols = sum("runtime_check_rank<" in l for l in nm.splitlines())
            record = dict(round=round_index, variant=variant, source=name, elapsed=wall,
                          cpu=user+system, rss_kib=rss, object_bytes=len(data),
                          checker_symbols=symbols, sha256=hashlib.sha256(data).hexdigest())
            samples.setdefault((name,variant),[]).append(record)
            print("F01_NATIVE",json.dumps(record),flush=True)
            with (evidence/"samples.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")

keys = ("elapsed","cpu","rss_kib","object_bytes")
summary=[]
for name,_ in chosen:
    row = {"source":name}
    for key in keys:
        a,b = (statistics.median(x[key] for x in samples[name,v]) for v in ("baseline","extents"))
        row[key] = {"baseline":a,"extents":b,"pct":100*(b/a-1) if a else None}
    row["emitted_checker_symbols"] = [samples[name,v][0]["checker_symbols"] for v in ("baseline","extents")]
    row["object_hash_equal_across_variants"] = {x["sha256"] for x in samples[name,"baseline"]} == {x["sha256"] for x in samples[name,"extents"]}
    summary.append(row)
    print("F01_NATIVE_SUMMARY",json.dumps(row),flush=True)
for key in ("elapsed","cpu","object_bytes"):
    a=sum(x[key]["baseline"] for x in summary)
    b=sum(x[key]["extents"] for x in summary)
    print("F01_AGGREGATE",key,"baseline",a,"extents",b,"pct",100*(b/a-1) if a else None,flush=True)
(evidence/"summary.json").write_text(json.dumps(summary,indent=2))
switch("baseline")
