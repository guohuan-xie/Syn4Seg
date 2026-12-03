#!/usr/bin/env python3
"""把三个实验的原始输出汇总成 LaTeX 表与一份 markdown 小结。"""
import argparse
import json
import os


def read_json(path):
    if not os.path.isfile(path):
        return None
    return json.load(open(path, encoding="utf-8"))


def dir_size_gb(path):
    total = 0
    if not os.path.isdir(path):
        return 0.0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / 2 ** 30


def count_files(path, exts=(".png", ".jpg")):
    if not os.path.isdir(path):
        return 0
    return sum(1 for f in os.listdir(path) if f.lower().endswith(exts))


def cost_table(img_t, ape_t, sabr_t, n_images, n_classes, storage_gb, downstream, gpu_name):
    if not (img_t and ape_t and sabr_t and n_images > 0):
        # 不要输出一张全是 0.00 的表：那会被人当成「几乎不花钱」
        return "% EXP1 未完整运行：需 timing_images.json / timing_synth.json / timing_sabr_synth.json 且合成图 > 0", 0.0

    def gh(sec):
        return sec / 3600.0

    per_class = int(round(n_images / max(1, n_classes)))
    synth_s = (img_t or {}).get("s_per_image_mean_steady", 0.0) * n_images
    load_synth = (img_t or {}).get("model_load_s", 0.0)
    infer_s = (ape_t or {}).get("infer_s", 0.0)
    post_s = (ape_t or {}).get("post_s", 0.0)
    adapt_s = (ape_t or {}).get("adapt_s", 0.0)
    sabr_s = (sabr_t or {}).get("wall_s", 0.0)
    total = synth_s + load_synth + adapt_s + infer_s + post_s + sabr_s

    def row(name, sec, n):
        per = sec / n if n else 0.0
        return f"{name} & {n} & {gh(sec):.2f} & {per:.3f} \\\\"

    rows = [row(f"SD3.5-large synthesis (${per_class}$/class)", synth_s + load_synth, n_images)]
    if adapt_s > 0:
        rows.append(f"VP fine-tuning (1-shot, once per split) & -- & {gh(adapt_s):.2f} & -- \\\\")
    rows += [
        row(r"\quad VP inference (initial mask $M_0$)", infer_s, n_images),
        row(r"\quad APF + APR", post_s, n_images),
        row("SABR (SAM-ViT-H)", sabr_s, n_images),
    ]

    cap = (r"Computational cost of Syn4Seg on PASCAL-$5^i$ (split 3, 1-shot), measured "
           r"end-to-end on a single " + gpu_name + r". Every per-image stage is timed on the actual "
           r"$" + str(n_images) + r"$ synthetic images of the split, with no extrapolation")
    if adapt_s > 0:
        cap += (r"; the fine-tuning row is the one-off cost of adapting the model on the 1-shot "
                r"support set, reported in GPU-hours only")
    cap += "."

    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{" + cap + "}",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Stage} & \textbf{Images} & \textbf{GPU-hours} & \textbf{sec/image} \\",
        r"\midrule",
    ] + rows + [
        r"\midrule",
        f"Total & {n_images} & {gh(total):.2f} & {total / max(1, n_images):.3f} \\\\",
        r"\midrule",
        f"Storage per class (images + masks) & -- & \\multicolumn{{2}}{{c}}{{{storage_gb / max(1, n_classes):.2f} GB}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
    ]
    if downstream:
        lines.append(f"% downstream novel mIoU {downstream:.2f} over {gh(total):.2f} GPU-hours "
                     f"= {downstream / gh(total):.4f} novel mIoU per GPU-hour")
    return "\n".join(lines), total


def stage_table(q):
    if not q:
        return "% EXP3 未运行"
    stages = ["M0", "M1", "M2", "M3"]
    label = {"M0": "initial mask $M_0$ (GFSS model)",
             "M1": "$+$ APF",
             "M2": "$+$ APR",
             "M3": "$+$ SABR"}
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Pseudo-label quality at each refinement stage, measured on "
        r"$" + str(q["config"]["images"]) + r"$ real PASCAL-$5^i$ images that do have ground truth. "
        r"The operators are the same ones applied to the synthetic images; ground truth is only "
        r"used here, to score them.}",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Stage} & \textbf{Base} & \textbf{Novel} & \textbf{Mean} & \textbf{Harmonic} "
        r"& \textbf{Novel P} & \textbf{Novel R} \\",
        r"\midrule",
    ]
    for s in stages:
        m = q["mIoU"][s]
        p = q["novel_precision_recall"][s]
        lines.append(f"{label[s]} & {m['base']:.2f} & {m['novel']:.2f} & {m['mean']:.2f} & "
                     f"{m['harmonic']:.2f} & {100 * p['precision']:.2f} & {100 * p['recall']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines)


_TEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#",
    "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _tex(s):
    r"""单遍转义：逐字符替换，避免先替换 \ 再转义它生成的 {}。"""
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in s)


def prompt_table(p, per_class=5):
    if not p:
        return "% EXP2 未运行"
    stats = p["stats"]
    cfg = p.get("config", {})
    if cfg.get("reused_from"):
        cap = (r"Prompts in the bank that was used to synthesise the training images of "
               r"PASCAL-$5^i$ split 3, five examples per class. The last two columns report the "
               r"maximum and mean pairwise cosine similarity over the whole bank, in the "
               r"dual-encoder (CLIP-L $+$ CLIP-G) embedding space in which HDIG filters.")
    else:
        cap = (r"Prompts accepted by HDIG for the five novel classes of PASCAL-$5^i$ split 3 "
               r"($\lambda_p=" + str(cfg.get("lambda_p", 0)) + r"$), five examples per class. The last two "
               r"columns report the maximum and mean pairwise cosine similarity over the whole accepted bank, "
               r"in the same dual-encoder embedding space used for filtering. Each accepted prompt is below "
               r"$\lambda_p$ from every prompt accepted before it; prompts accepted within the same generation "
               r"batch are not compared with each other, so the maximum may exceed $\lambda_p$.")
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{" + cap + "}",
        r"\small",
        r"\begin{tabular}{@{}p{0.16\columnwidth}p{0.62\columnwidth}cc@{}}",
        r"\toprule",
        r"\textbf{Class} & \textbf{Accepted prompts} & \textbf{max} & \textbf{mean} \\",
        r"\midrule",
    ]
    for name, samples in p["samples"].items():
        st = stats.get(name) or {}
        shown = [f"{chr(97 + i)}) {_tex(s)}" for i, s in enumerate(samples[:per_class])]
        cell = r" \newline ".join(shown) if shown else "--"
        lines.append(f"{_tex(name)} & {cell} & "
                     f"{st.get('max_pairwise_cosine', 0):.3f} & "
                     f"{st.get('mean_pairwise_cosine', 0):.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--downstream-novel-miou", type=float, default=0.0)
    args = ap.parse_args()

    work = os.path.abspath(args.work_root)
    out_dir = os.path.abspath(args.out_dir or os.path.join(work, "tables"))
    os.makedirs(out_dir, exist_ok=True)

    img_t = read_json(os.path.join(work, "timing_images.json"))
    ape_t = read_json(os.path.join(work, "timing_synth.json"))
    sabr_t = read_json(os.path.join(work, "timing_sabr_synth.json"))
    exp2 = read_json(os.path.join(work, "exp2_prompts.json"))
    exp3 = read_json(os.path.join(work, "exp3_stage_quality.json"))

    img_dir = os.path.join(work, "images", "pascal")
    mask_dir = os.path.join(work, "masks_synth")
    n_images = count_files(img_dir)
    n_classes = len(exp2["samples"]) if exp2 else 5
    storage = dir_size_gb(img_dir) + dir_size_gb(mask_dir)
    gpu_name = ((img_t or {}).get("settings") or {}).get("gpu", "H800")

    cost_tex, total_s = cost_table(img_t, ape_t, sabr_t, n_images, n_classes, storage,
                                   args.downstream_novel_miou, gpu_name)
    open(os.path.join(out_dir, "exp1_cost.tex"), "w", encoding="utf-8").write(cost_tex)
    open(os.path.join(out_dir, "exp2_prompts.tex"), "w", encoding="utf-8").write(prompt_table(exp2))
    open(os.path.join(out_dir, "exp3_stage_quality.tex"), "w", encoding="utf-8").write(stage_table(exp3))

    md = ["# 三个实验的实测结果", ""]
    md.append(f"- GPU: {gpu_name}")
    md.append(f"- 合成图像数: {n_images}（{n_classes} 个类）")
    md.append(f"- 全流程 GPU 时间: {total_s / 3600:.2f} h")
    if img_t:
        md.append(f"- SD3.5 单图稳态耗时: {img_t.get('s_per_image_mean_steady', 0.0):.2f} s"
                  f"（覆盖 {img_t.get('images', 0)} 张）")
    if ape_t:
        if ape_t.get("adapt_s"):
            md.append(f"- 1-shot 微调（一次性）: {ape_t['adapt_s']:.1f} s")
        md.append(f"- VP 推理 {ape_t['infer_s']:.1f} s / APF+APR {ape_t['post_s']:.1f} s")
    if sabr_t:
        md.append(f"- SABR 总计 {sabr_t['wall_s'] / 60:.1f} min")
    if exp3:
        md += ["", "## 逐阶段掩码质量（真实图 + GT）", "",
               f"{'stage':6s}{'base':>8s}{'novel':>8s}{'mean':>8s}{'harm':>8s}"]
        for s in ["M0", "M1", "M2", "M3"]:
            m = exp3["mIoU"][s]
            md.append(f"{s:6s}{m['base']:8.2f}{m['novel']:8.2f}{m['mean']:8.2f}{m['harmonic']:8.2f}")
        md += ["", "改动像素比例:"] + [f"- {k}: {100 * v:.2f}%"
                                  for k, v in exp3["changed_pixel_ratio"].items()]
    if exp2:
        md += ["", "## prompt bank 多样性", ""]
        for name, st in exp2["stats"].items():
            if st:
                md.append(f"- {name}: n={st['n']}, max cos={st['max_pairwise_cosine']:.3f}, "
                          f"mean cos={st['mean_pairwise_cosine']:.3f}")
    open(os.path.join(work, "EXPERIMENT_RESULTS.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nLaTeX 表写到 {out_dir}")


if __name__ == "__main__":
    main()
