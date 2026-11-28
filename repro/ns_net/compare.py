"""Paper (arXiv 2508.01248 v5, Tables I-V) vs SynthScope bench_eval results for ns_net; also the official log_test.log
(HorizonTEL/NS-Net @ 930c8aa) per subset where it has the row. Writes paper_vs_synthscope.json and prints tables.

Usage: python repro/ns_net/compare.py [tolerance_points=1.0] [bench_results_dir] [out_json]
(defaults: the repository's repro/bench_results and repro/ns_net/paper_vs_synthscope.json)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BR = HERE.parent / "bench_results"        # overridden by argv[2]
OUT = HERE / "paper_vs_synthscope.json"   # overridden by argv[3]

# Table I (F.Acc; R.Acc column 97.7; mAcc 93.2 = mean over the 18 columns) and Table II (AP; mAP 99.2).
T1 = {"progan": 100.0, "cyclegan": 99.9, "biggan": 100.0, "stylegan": 95.7, "stylegan2": 98.6, "gaugan": 98.5,
      "stargan": 100.0, "whichfaceisreal": 68.9, "deepfake": 60.6, "stable_diffusion_v_1_4": 100.0,
      "stable_diffusion_v_1_5": 99.9, "ADM": 85.3, "Glide": 97.2, "Midjourney": 77.4, "wukong": 100.0, "VQDM": 98.9,
      "DALLE2": 98.8}
T2 = {"progan": 100.0, "cyclegan": 100.0, "biggan": 99.7, "stylegan": 99.8, "stylegan2": 99.9, "gaugan": 97.0,
      "stargan": 100.0, "whichfaceisreal": 99.5, "deepfake": 95.2, "stable_diffusion_v_1_4": 100.0,
      "stable_diffusion_v_1_5": 100.0, "ADM": 100.0, "Glide": 99.8, "Midjourney": 97.0, "wukong": 100.0, "VQDM": 100.0,
      "DALLE2": 100.0}
# Table III (UFD diffusion subsets: F.Acc, AP; means R.Acc 99.9, F.Acc 97.0, Acc 98.5, AP 99.9).
T3 = {"guided": (85.3, 99.4), "glide_50_27": (96.7, 99.9), "glide_100_10": (98.0, 99.9), "glide_100_27": (96.4, 99.8),
      "ldm_100": (100.0, 100.0), "ldm_200": (100.0, 100.0), "ldm_200_cfg": (100.0, 100.0), "dalle": (100.0, 100.0)}
# Table IV (AIGIBench F.Acc; Real 88.0; Average 87.0). Folder names on disk differ for two rows.
T4 = {"R3GAN": 98.5, "StyleGAN3": 99.6, "StyleGAN-XL": 99.3, "StyleSwim": 99.8, "FLUX1-dev": 96.2, "Midjourney": 94.8,
      "GLIDE": 96.6, "Imagen3": 99.5, "SD3": 99.9, "SDXL": 99.9, "BLIP": 100.0, "Infinite_ID": 92.2, "IP_Adapter": 99.8,
      "SocialRF": 18.4, "CommunityAI": 8.9}
# Table V (ARForensics: Acc, AP; mean 98.3 / 99.7).
T5 = {"LlamaGen": (99.2, 99.9), "Janus_Pro": (99.9, 100.0), "VAR": (98.1, 99.8), "Infinity": (100.0, 100.0),
      "Open_MAGVIT2": (91.2, 98.0), "Switti": (99.9, 100.0), "RAR": (99.9, 100.0)}


# Official log_test.log, AIGIBench section (r_acc, f_acc, ap) for all 25 subsets; mean 88.3 / 66.6 / 83.0.
LOG_AIGI = {"SD3": (89.1, 99.9, 98.9), "R3GAN": (87.0, 98.5, 91.3), "SocialRF": (99.6, 18.4, 74.6),
            "BLIP": (98.4, 100.0, 100.0), "CommunityAI": (100.0, 8.9, 54.0), "GLIDE": (90.3, 96.6, 96.1),
            "E4S": (78.7, 4.4, 49.4), "Imagen3": (86.0, 99.5, 95.9), "InSwap": (90.7, 16.9, 67.5),
            "FaceSwap": (90.3, 11.1, 62.5), "Infinite-ID": (87.8, 92.2, 91.8), "ProGAN": (100.0, 100.0, 100.0),
            "FLUX1-dev": (85.7, 96.2, 94.1), "StyleSwim": (85.8, 99.8, 97.8), "SDXL": (88.4, 99.9, 98.2),
            "SimSwap": (90.5, 21.7, 69.5), "IP-Adapter": (86.6, 99.8, 96.2), "DALLE-3": (86.2, 0.1, 42.2),
            "StyleGAN-XL": (85.7, 99.3, 96.1), "WFIR": (100.0, 69.3, 99.4), "StyleGAN3": (86.9, 99.6, 99.4),
            "PhotoMaker": (86.3, 41.9, 67.8), "Midjourney": (64.4, 94.8, 90.0), "BlendFace": (77.3, 16.2, 54.4),
            "InstantID": (86.9, 78.9, 87.7)}
LOG_NAME = {"Infinite-ID": "Infinite_ID", "IP-Adapter": "IP_Adapter"}


def load(tag):
    p = BR / f"{tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    pg = d["per_generator"]
    return {g["generator"] if isinstance(g, dict) and "generator" in g else k: g
            for k, g in (pg.items() if isinstance(pg, dict) else ((x.get("generator"), x) for x in pg))}


def pooled_acc(r):
    n0, n1 = r.get("n_real"), r.get("n_fake")
    if n0 is None or n1 is None:
        return None
    return (r["real_acc"] * n0 + r["fake_acc"] * n1) / (n0 + n1)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def row(name, paper, ours, tol):
    d = None if ours is None else ours - paper
    ok = None if d is None else abs(d) <= tol
    print(f"    {name:26s} paper {paper:6.1f}  ours {('%6.2f' % ours) if ours is not None else '   n/a'}  "
          f"d {('%+6.2f' % d) if d is not None else '   n/a'}  {'y' if ok else ('n' if ok is False else '?')}")
    return {"paper": paper, "synthscope": ours, "delta": d, "within_tol": ok}


def main():
    out = {}
    global BR
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    if len(sys.argv) > 2:
        BR = Path(sys.argv[2])
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT
    ufd, aigcd, df, aigi_a, aigi_b, arf = (load(t) for t in ("ns_net_ufd", "ns_net_aigcdetect", "ns_net_deepfake",
                                                            "ns_net_aigibench_a", "ns_net_aigibench_b",
                                                            "ns_net_arforensics"))
    aigi = dict(aigi_a or {}, **(aigi_b or {})) or None
    if ufd:
        print("Table III UFD (F.Acc / AP):")
        t = {g: {"f_acc": row(g + " F.Acc", p[0], ufd[g]["fake_acc"], tol), "ap": row(g + " AP", p[1], ufd[g]["ap"], tol)}
             for g, p in T3.items()}
        t["mean"] = {"r_acc": row("mean R.Acc", 99.9, mean(ufd[g]["real_acc"] for g in T3), tol),
                     "f_acc": row("mean F.Acc", 97.0, mean(ufd[g]["fake_acc"] for g in T3), tol),
                     "acc": row("mean Acc", 98.5, mean(ufd[g]["acc"] for g in T3), tol),
                     "ap": row("mean AP", 99.9, mean(ufd[g]["ap"] for g in T3), tol)}
        out["table3_ufd"] = t
    if aigcd:
        both = dict(aigcd, **(df or {}))
        print("Tables I/II AIGCDetectBenchmark (F.Acc / AP):")
        t = {g: {"f_acc": row(g + " F.Acc", T1[g], both[g]["fake_acc"] if g in both else None, tol),
                 "ap": row(g + " AP", T2[g], both[g]["ap"] if g in both else None, tol)} for g in T1}
        racc = mean(both[g]["real_acc"] for g in T1 if g in both)
        t["mean"] = {"r_acc": row("R.Acc (mean of subsets)", 97.7, racc, tol),
                     "macc_18col": row("mAcc (18 columns)", 93.2,
                                       mean([racc] + [both[g]["fake_acc"] for g in T1 if g in both]), tol),
                     "map": row("mAP", 99.2, mean(both[g]["ap"] for g in T2 if g in both), tol)}
        out["tables1_2_aigcdetect"] = t
    if aigi:
        print("Table IV AIGIBench (F.Acc):")
        t = {g: row(g, p, aigi[g]["fake_acc"] if g in aigi else None, tol) for g, p in T4.items()}
        racc = mean(aigi[g]["real_acc"] for g in T4 if g in aigi)
        t["real"] = row("Real (mean R.Acc, 15 subsets)", 88.0, racc, tol)
        t["average_16col"] = row("Average (Real + 15 F.Acc)", 87.0,
                                 mean([racc] + [aigi[g]["fake_acc"] for g in T4 if g in aigi]), tol)
        out["table4_aigibench"] = t
        print("AIGIBench, all 25 subsets vs the official log_test.log (r_acc / f_acc / ap):")
        logt = {}
        for g, (racc, facc, ap) in LOG_AIGI.items():
            gg = LOG_NAME.get(g, g)
            if gg in aigi:
                o = aigi[gg]
                logt[gg] = {"log": [racc, facc, ap], "synthscope": [o["real_acc"], o["fake_acc"], o["ap"]]}
                print(f"    {gg:14s} log {racc:5.1f} {facc:5.1f} {ap:5.1f}   ours {o['real_acc']:6.2f} {o['fake_acc']:6.2f} "
                      f"{o['ap']:6.2f}")
        if len(logt) == 25:
            print("    mean (25)      log  88.3  66.6  83.0   ours "
                  + " ".join(f"{mean(v['synthscope'][i] for v in logt.values()):6.2f}" for i in range(3)))
        out["aigibench_vs_official_log"] = logt
    if arf:
        print("Table V ARForensics (Acc / AP):")
        t = {g: {"acc": row(g + " Acc", p[0], arf[g]["acc"], tol), "ap": row(g + " AP", p[1], arf[g]["ap"], tol)}
             for g, p in T5.items()}
        t["mean"] = {"acc": row("mean Acc", 98.3, mean(arf[g]["acc"] for g in T5), tol),
                     "ap": row("mean AP", 99.7, mean(arf[g]["ap"] for g in T5), tol)}
        out["table5_arforensics"] = t
    out_path.write_text(json.dumps({"tolerance_points": tol, "tables": out}, indent=1))


if __name__ == "__main__":
    main()
