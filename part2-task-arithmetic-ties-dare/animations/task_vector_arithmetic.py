"""task-vector-arithmetic: four task vectors from theta_0 in one valley; full-length sum overshoots,
lambda = 0.2 keeps the merge inside (cell 5 chose 0.2), and negation steps away from one task."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

# ---- illustrative landscape: one bowl-shaped valley (same palette as Part 1) ----
X_RANGE, Y_RANGE = (-5.0, 5.0), (-3.0, 3.0)
PANEL_W, PANEL_H = 8.4, 5.04
PANEL_C = np.array([-2.55, -0.45, 0])
VALLEY_C, VALLEY_R = np.array([0.0, -0.6]), np.array([3.6, 2.2])


def landscape_image() -> np.ndarray:
    h, w = 252, 420
    ys, xs = np.mgrid[Y_RANGE[1]:Y_RANGE[0]:h * 1j, X_RANGE[0]:X_RANGE[1]:w * 1j]
    q = ((xs - VALLEY_C[0]) / VALLEY_R[0]) ** 2 + ((ys - VALLEY_C[1]) / VALLEY_R[1]) ** 2
    L = np.floor(np.clip(q, 0, 2.2) / 2.2 * 9) / 9  # banding gives a contour-map look
    low, high = np.array([14, 32, 66]), np.array([104, 78, 122])
    return (low + (high - low) * L[..., None]).astype(np.uint8)


def to_screen(p) -> np.ndarray:
    x, y = p
    sx = (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) - 0.5
    sy = (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) - 0.5
    return PANEL_C + np.array([sx * PANEL_W, sy * PANEL_H, 0])


THETA0 = np.array([0.0, -1.5])
LENGTH = 1.6
TASKS = [  # (label, angle in degrees, colour)
    (r"\tau_{\mathrm{rotated}}", 20, RED),
    (r"\tau_{\mathrm{inverted}}", 70, ORANGE),
    (r"\tau_{\mathrm{blurred}}", 110, TEAL),
    (r"\tau_{\mathrm{shifted}}", 160, PURPLE),
]
VECS = [LENGTH * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for _, a, _ in TASKS]
SUM = sum(VECS)
LAM_MERGE = 0.2


class TaskVectorArithmetic(Scene):
    def construct(self):
        img = ImageMobject(landscape_image())
        img.stretch_to_fit_width(PANEL_W).stretch_to_fit_height(PANEL_H).move_to(PANEL_C)
        frame = Rectangle(width=PANEL_W, height=PANEL_H, color=GREY_D, stroke_width=1.5).move_to(PANEL_C)
        eq = MathTex(r"\theta", "=", r"\theta_0", "+", r"\lambda", r"\sum_i \tau_i", font_size=42).to_edge(UP, buff=0.3)
        eq.set_color_by_tex(r"\lambda", YELLOW)
        caption = Text("illustrative 2-D cartoon; the real vectors have 466,698 entries", font_size=16, color=GREY_B)
        caption.next_to(frame, DOWN, buff=0.18).align_to(frame, LEFT)

        p0 = to_screen(THETA0)
        dot0 = Dot(p0, radius=0.1, color=WHITE)
        lab0 = MathTex(r"\theta_0", font_size=34).next_to(dot0, DOWN, buff=0.12).add_background_rectangle(opacity=0.6)

        arrows, labels, circles = VGroup(), VGroup(), VGroup()
        for (tex, _, col), v in zip(TASKS, VECS):
            tip = to_screen(THETA0 + v)
            arrows.add(Arrow(p0, tip, buff=0, color=col, stroke_width=5, max_tip_length_to_length_ratio=0.18))
            circles.add(Circle(radius=0.42, color=col, stroke_width=2).set_fill(col, 0.15).move_to(tip))
            direction = (tip - p0) / np.linalg.norm(tip - p0)
            labels.add(MathTex(tex, font_size=34, color=col).move_to(tip + 0.9 * direction).add_background_rectangle(opacity=0.5))

        panel_x = 4.75
        def panel(text: str, colour=WHITE) -> Text:
            return Text(text, font_size=23, color=colour, line_spacing=1.1).move_to([panel_x, 0.2, 0])

        lam = ValueTracker(1.0)
        sum_arrow = always_redraw(lambda: Arrow(p0, to_screen(THETA0 + lam.get_value() * SUM), buff=0,
                                                color=YELLOW, stroke_width=6, max_tip_length_to_length_ratio=0.12))
        sum_dot = always_redraw(lambda: Dot(to_screen(THETA0 + lam.get_value() * SUM), radius=0.09, color=YELLOW))
        lam_lab = always_redraw(lambda: MathTex(r"\lambda = " + f"{lam.get_value():.1f}", font_size=30, color=YELLOW)
                                .next_to(sum_dot, RIGHT, buff=0.18).add_background_rectangle(opacity=0.6))

        self.add(img, frame, eq, caption, dot0, lab0)
        self.wait(0.3)

        # 1) four task vectors grow out of theta_0
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.25),
                  FadeIn(circles), FadeIn(labels), run_time=1.8)

        # 2) tip-to-tail: the full-length sum leaves the valley
        txt1 = panel("λ = 1:\nfull steps\novershoot", YELLOW)
        offsets, acc = [], np.zeros(2)
        for v in VECS:
            offsets.append(to_screen(THETA0 + acc) - p0)
            acc = acc + v
        self.play(*[a.animate.shift(o) for a, o in zip(arrows, offsets)], FadeOut(labels), run_time=1.6)
        end_dot = Dot(to_screen(THETA0 + SUM), radius=0.09, color=YELLOW)
        end_lab = MathTex(r"\theta_0 + \sum_i \tau_i", font_size=32, color=YELLOW).next_to(end_dot, RIGHT, buff=0.15)
        end_lab.add_background_rectangle(opacity=0.6)
        self.play(FadeIn(end_dot), FadeIn(end_lab), FadeIn(txt1), run_time=0.7)
        self.wait(0.5)

        # 3) scale the sum down to lambda = 0.2: inside the valley, partway to every task
        self.add(sum_arrow, sum_dot, lam_lab)
        self.play(FadeOut(end_dot), FadeOut(end_lab), arrows.animate.set_opacity(0.25), run_time=0.5)
        txt2 = panel("λ = 0.2:\nsafe, partway\nto every task", YELLOW)
        self.play(FadeOut(txt1), FadeIn(txt2), run_time=0.4)
        self.play(lam.animate.set_value(LAM_MERGE), run_time=1.6, rate_func=smooth)
        self.wait(0.4)

        # 4) negation: step away from the inverted task
        start = to_screen(THETA0 + LAM_MERGE * SUM)
        neg_end = start - 0.9 * (to_screen(THETA0 + VECS[1]) - p0)
        neg = DashedVMobject(Arrow(start, neg_end, buff=0, color=ORANGE, stroke_width=5), num_dashes=10)
        neg_lab = MathTex(r"-\,\mu\,\tau_{\mathrm{inverted}}", font_size=32, color=ORANGE)
        neg_lab.next_to(neg_end, LEFT, buff=0.1).add_background_rectangle(opacity=0.6)
        txt3 = panel("negation:\nstep away from\none task", ORANGE)
        self.play(Create(neg), FadeIn(neg_lab), FadeOut(txt2), FadeIn(txt3), run_time=1.3)
        self.wait(0.9)

        # 5) back to the opening frame so the GIF loops
        self.play(FadeOut(VGroup(arrows, circles, sum_arrow, sum_dot, lam_lab, neg, neg_lab, txt3)), run_time=0.8)
        self.remove(sum_arrow, sum_dot, lam_lab)
        lam.set_value(1.0)
        self.wait(0.3)
