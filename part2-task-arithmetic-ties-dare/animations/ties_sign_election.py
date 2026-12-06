"""ties-sign-election: 20 entries of 4 task vectors; the plain mean cancels contested entries,
TIES trims to each row's top 20%, elects a sign per entry and averages only the agreeing values."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

N, ROWS = 20, ["rotated", "inverted", "blurred", "shifted"]
rng = np.random.default_rng(4)
V = rng.uniform(0.03, 0.14, (4, N)) * rng.choice([-1, 1], (4, N))  # small, unrelated changes
LARGE = {  # (row, entry): value -- each row's four largest entries; several entries are contested
    (0, 1): 0.90, (0, 3): 0.80, (0, 10): -0.85, (0, 15): 0.70,
    (1, 1): 0.70, (1, 5): -0.90, (1, 12): 0.80, (1, 18): -0.60,
    (2, 3): -0.50, (2, 7): 0.90, (2, 10): -0.70, (2, 15): -0.45,
    (3, 5): 0.40, (3, 7): 0.75, (3, 12): -0.50, (3, 18): -0.85,
}
for (r, c), v in LARGE.items():
    V[r, c] = v
KEEP = np.zeros_like(V, dtype=bool)
for r in range(4):
    KEEP[r, np.argsort(-np.abs(V[r]))[:4]] = True  # trim: top 20% of 20 entries per row
TRIMMED = np.where(KEEP, V, 0.0)
ELECTED = np.sign(TRIMMED.sum(0))
AGREE = KEEP & (np.sign(V) == ELECTED)
MEAN = V.mean(0)
TIES = np.where(AGREE.sum(0) > 0, (V * AGREE).sum(0) / np.maximum(AGREE.sum(0), 1), 0.0)

X0, DX, BAR_W = -4.4, 0.45, 0.26
ROW_Y = [2.15, 1.05, -0.05, -1.15]
MERGED_Y = -2.75
ROW_SCALE, MERGED_SCALE = 0.48, 0.8


def bar(x: float, y0: float, h: float, colour, opacity: float = 0.95) -> Rectangle:
    height = max(abs(h), 0.012)
    r = Rectangle(width=BAR_W, height=height, stroke_width=0).set_fill(colour, opacity)
    return r.move_to([x, y0 + np.sign(h) * height / 2, 0])


class TiesSignElection(Scene):
    def construct(self):
        steps = VGroup(Text("Trim", font_size=28), Text("→", font_size=28), Text("Elect sign", font_size=28),
                       Text("→", font_size=28), Text("Disjoint merge", font_size=28)).arrange(RIGHT, buff=0.25)
        steps.to_edge(UP, buff=0.25)

        xs = [X0 + i * DX for i in range(N)]
        rows = VGroup()
        bars = {}
        for r, (name, y0) in enumerate(zip(ROWS, ROW_Y)):
            base = Line([xs[0] - 0.35, y0, 0], [xs[-1] + 0.35, y0, 0], color=GREY_D, stroke_width=1.5)
            lab = Text(name, font_size=22, color=GREY_A).next_to(base, LEFT, buff=0.3)
            group = VGroup(base, lab)
            for c in range(N):
                b = bar(xs[c], y0, V[r, c] * ROW_SCALE, BLUE if V[r, c] > 0 else RED)
                bars[(r, c)] = b
                group.add(b)
            rows.add(group)

        sep = DashedLine([xs[0] - 1.6, -1.95, 0], [xs[-1] + 0.4, -1.95, 0], color=GREY_C, stroke_width=1.5)
        mbase = Line([xs[0] - 0.35, MERGED_Y, 0], [xs[-1] + 0.35, MERGED_Y, 0], color=GREY_B, stroke_width=2)
        mlab = Text("merged", font_size=24, weight=BOLD).next_to(mbase, LEFT, buff=0.3)

        t = ValueTracker(0.0)  # 0 = plain mean, 1 = TIES
        merged = always_redraw(lambda: VGroup(*[
            bar(xs[c], MERGED_Y, ((1 - t.get_value()) * MEAN[c] + t.get_value() * TIES[c]) * MERGED_SCALE,
                BLUE if ((1 - t.get_value()) * MEAN[c] + t.get_value() * TIES[c]) > 0 else RED)
            for c in range(N)]))
        mode_mean = Text("plain mean", font_size=24, color=YELLOW).move_to([5.9, MERGED_Y + 0.15, 0])
        mode_ties = Text("TIES", font_size=26, color=YELLOW).move_to([5.9, MERGED_Y + 0.15, 0])
        legend = VGroup(
            VGroup(Square(0.2, stroke_width=0).set_fill(BLUE, 1), Text("positive change", font_size=16, color=GREY_A)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.2, stroke_width=0).set_fill(RED, 1), Text("negative change", font_size=16, color=GREY_A)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([5.8, 1.6, 0])

        signs = VGroup()
        for c in range(N):
            if KEEP[:, c].any():
                s = Text("+" if ELECTED[c] > 0 else "−", font_size=26, weight=BOLD,
                         color=BLUE if ELECTED[c] > 0 else RED)
                signs.add(s.move_to([xs[c], -1.74, 0]))

        self.add(steps, rows, sep, mbase, mlab, merged, mode_mean, legend)
        self.wait(1.2)

        # 1) Trim: everything outside each row's top 20% fades out
        small = [bars[(r, c)] for r in range(4) for c in range(N) if not KEEP[r, c]]
        self.play(steps[0].animate.set_color(YELLOW), *[b.animate.set_fill(opacity=0.12) for b in small], run_time=1.3)
        self.wait(0.4)

        # 2) Elect sign: majority by total mass; dissenting kept values grey out
        dissent = [bars[(r, c)] for r in range(4) for c in range(N) if KEEP[r, c] and not AGREE[r, c]]
        self.play(steps[0].animate.set_color(WHITE), steps[2].animate.set_color(YELLOW), FadeIn(signs),
                  *[b.animate.set_fill(GREY_B, opacity=0.35) for b in dissent], run_time=1.3)
        self.wait(0.4)

        # 3) Disjoint merge: average only the agreeing values
        self.play(steps[2].animate.set_color(WHITE), steps[4].animate.set_color(YELLOW),
                  t.animate.set_value(1.0), FadeOut(mode_mean), FadeIn(mode_ties), run_time=1.6, rate_func=smooth)
        self.wait(1.4)

        # 4) back to the opening frame so the GIF loops
        restore = [bars[(r, c)].animate.set_fill(BLUE if V[r, c] > 0 else RED, opacity=0.95)
                   for r in range(4) for c in range(N)]
        self.play(*restore, FadeOut(signs), steps[4].animate.set_color(WHITE), t.animate.set_value(0.0),
                  FadeOut(mode_ties), FadeIn(mode_mean), run_time=1.0)
        self.wait(0.3)
