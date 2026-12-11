# -*- coding: utf-8 -*-
"""ファーストビュー用の層画像を作る。

images/layers/ の JPEG（層以外がマゼンタ #FF00FF）から、
  - マゼンタを透過にしたPNG（原寸）          → images/layers/NN-name.png
  - ページ用に幅1920pxへ縮めたWebP／JPEG     → images/layers/web/
を書き出す。実行: py tools/make_layers.py
"""
import os
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.path.join(ROOT, "images", "layers")
WEB = os.path.join(L, "web")
os.makedirs(WEB, exist_ok=True)
WEB_W = 1920

# 崖の層に残っていた庵の軒先の影（黒い四角）。原寸での実測範囲: x0, y0, x1, y1
CLIFF_BLACK_BOX = (1148, 1102, 1234, 1182)


def load(name):
    return np.asarray(Image.open(os.path.join(L, name)).convert("RGB")).astype(np.float32)


def key_magenta(rgb):
    """マゼンタからの遠さでアルファを作り、縁のにじみを消す。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # マゼンタらしさ: R と B が高く G が低いほど大きい（0〜255）
    magness = np.minimum(r, b) - g
    # 純マゼンタは 255 付近、JPEGのにじみは 30〜200。30以下を不透明、120以上を透明にする
    alpha = np.clip((120.0 - magness) / 90.0, 0, 1)
    a_img = Image.fromarray((alpha * 255).astype(np.uint8), "L")
    # 縁を1px削ってから少しぼかす（マゼンタの縁取りを落とす）
    a_img = a_img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    alpha = np.asarray(a_img).astype(np.float32) / 255.0

    # マゼンタかぶりを抜く。どの層にも紫・マゼンタ系の色は本来ないので、層全体にかける
    spill = np.clip(np.minimum(r, b) - g, 0, None)
    out = rgb.copy()
    out[..., 0] = r - spill
    out[..., 2] = b - spill
    return np.clip(out, 0, 255), alpha


def match_sky(orig, sky, visible):
    """空の層の色を、元の絵で空が見えている部分の色に合わせる。

    visible: 元の絵で空がそのまま見えている画素（枝・森・崖・海に隠れていない所）。
    行ごと・列ごとに「元の絵の平均色 ÷ 空の層の平均色」を求め、なめらかにして掛ける。
    雲の形は変えず、全体の色みと縦横のグラデーションだけを寄せる。
    """
    h, w, _ = sky.shape
    out = sky.copy()
    for axis in (1, 0):  # 1: 行ごと（縦のグラデーション） → 0: 列ごと（横のグラデーション）
        n = visible.sum(axis=axis).astype(np.float32)
        ok = n > (w if axis == 1 else h) * 0.08  # 見えている画素が十分ある行・列だけ使う
        idx = np.arange(len(n))
        for c in range(3):
            so = (orig[..., c] * visible).sum(axis=axis)
            ss = (out[..., c] * visible).sum(axis=axis)
            gain = np.where(ok, so / np.maximum(ss, 1), np.nan)
            gain = np.interp(idx, idx[ok], gain[ok])          # 使えない行・列は近くの値で埋める
            k = 121
            pad = np.pad(gain, k // 2, mode="edge")
            gain = np.convolve(pad, np.ones(k) / k, mode="valid")  # なめらかにする
            out[..., c] *= gain[:, None] if axis == 1 else gain[None, :]
    return np.clip(out, 0, 255)


def save_layer(name, rgb, alpha):
    rgba = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    im.save(os.path.join(L, name + ".png"), optimize=True)
    small = im.resize((WEB_W, round(im.height * WEB_W / im.width)), Image.LANCZOS)
    small.save(os.path.join(WEB, name + ".webp"), quality=84, method=6)
    return im


def main():
    orig = load("00-original.jpg")
    h, w, _ = orig.shape

    # 元の絵と空は不透明のまま、ページ用に縮めるだけ
    for name in ("00-original", "01-sky"):
        im = Image.open(os.path.join(L, name + ".jpg")).convert("RGB")
        im.resize((WEB_W, round(im.height * WEB_W / im.width)), Image.LANCZOS).save(
            os.path.join(WEB, name + ".jpg"), quality=84, optimize=True, progressive=True)

    alphas = {}
    for name in ("02-sea", "03-cliff", "04-forest", "04b-bushes", "05-traveler", "06-branches"):
        if not os.path.exists(os.path.join(L, name + ".jpg")):
            print(name, ": 元画像がないので飛ばす")
            continue
        rgb, alpha = key_magenta(load(name + ".jpg"))

        if name == "03-cliff":
            # 四角の部分は透過にする（後ろの海と、手前の森の層が見える）。縁は少しぼかす
            x0, y0, x1, y1 = CLIFF_BLACK_BOX
            hole = np.zeros((h, w), np.uint8)
            hole[y0:y1, x0:x1] = 255
            hole = np.asarray(Image.fromarray(hole, "L").filter(ImageFilter.GaussianBlur(2))).astype(np.float32) / 255
            alpha = alpha * (1 - hole)

        # 元の絵と同じ位置にあるかの目安（不透明部分の色の差の平均。小さいほど一致）
        m = alpha > 0.95
        diff = np.abs(rgb[m] - orig[m]).mean() if m.any() else -1
        ys, xs = np.where(alpha > 0.5)
        print(f"{name}: 範囲 x {xs.min()}-{xs.max()} y {ys.min()}-{ys.max()} / 元絵との差 {diff:.1f}")
        save_layer(name, rgb, alpha)
        alphas[name] = alpha

    # 空の色合わせ: どの層にも隠れていない所だけで元の絵と比べる（元の 01-sky.jpg は残す）
    covered = np.zeros((h, w), bool)
    for a in alphas.values():
        covered |= a > 0.02
    covered = np.asarray(Image.fromarray((covered * 255).astype(np.uint8), "L").filter(ImageFilter.MaxFilter(9))) > 0
    sky = load("01-sky.jpg")
    matched = match_sky(orig, sky, (~covered).astype(np.float32))
    vis = ~covered
    print("空: 元絵との差  補正前 %.1f → 補正後 %.1f" % (np.abs(sky[vis] - orig[vis]).mean(), np.abs(matched[vis] - orig[vis]).mean()))
    im = Image.fromarray(matched.astype(np.uint8), "RGB")
    im.save(os.path.join(L, "01-sky-matched.jpg"), quality=92, optimize=True)
    im.resize((WEB_W, round(im.height * WEB_W / im.width)), Image.LANCZOS).save(
        os.path.join(WEB, "01-sky-matched.jpg"), quality=84, optimize=True, progressive=True)

    for f in sorted(os.listdir(WEB)):
        print(f"  web/{f}: {os.path.getsize(os.path.join(WEB, f)) // 1024} KB")


if __name__ == "__main__":
    main()
