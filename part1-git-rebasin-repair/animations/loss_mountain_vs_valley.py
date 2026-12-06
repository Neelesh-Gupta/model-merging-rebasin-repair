"""loss-mountain-vs-valley: the chord between two independently trained nets climbs a ridge;
after permuting B into A's copy of the valley, the chord stays low (barriers 2.03 -> 0.21 from cells 3 and 5)."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

# ---- illustrative landscape: two identical valleys (mirror copies of one solution) ----
X_RANGE, Y_RANGE = (-5.0, 5.0), (-3.0, 3.0)
PANEL_W, PANEL_H = 7.4, 4.44
PANEL_C = np.array([-3.05, -0.35, 0])


def landscape(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    q1 = ((x + 2.5) / 1.25) ** 2 + (y / 1.2) ** 2
    q2 = ((x - 2.5) / 1.25) ** 2 + (y / 1.2) ** 2
    return -np.log(np.exp(-q1) + np.exp(-q2) + 1e-9)  # soft minimum of two bowls


def landscape_image() -> np.ndarray:
    h, w = 222, 370
    ys, xs = np.mgrid[Y_RANGE[1]:Y_RANGE[0]:h * 1j, X_RANGE[0]:X_RANGE[1]:w * 1j]
    L = np.clip(landscape(xs, ys), 0, 6) / 6
    L = np.floor(L * 9) / 9  # banding gives a contour-map look
    low, high = np.array([14, 32, 66]), np.array([104, 78, 122])
    img = low + (high - low) * L[..., None]
    return img.astype(np.uint8)


def to_screen(p) -> np.ndarray:
    x, y = p
    sx = (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) - 0.5
    sy = (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) - 0.5
    return PANEL_C + np.array([sx * PANEL_W, sy * PANEL_H, 0])


A_POS = to_screen((-3.3, 0.6))
B_POS = to_screen((3.0, -0.7))
PB_POS = to_screen((-3.0, -0.7))  # mirror copy of B inside A's valley


def hill(a: float) -> float:  # stylised loss along the naive line, barrier 2.03 (cell 3)
    return 0.10 + 2.03 * np.sin(np.pi * a) ** 2


def bump(a: float) -> float:  # stylised loss along the aligned line, barrier 0.21 (cell 5)
    return 0.10 + 0.21 * np.sin(np.pi * a) ** 2


class LossMountainVsValley(Scene):
    def construct(self):
        img = ImageMobject(landscape_image())
        img.stretch_to_fit_width(PANEL_W).stretch_to_fit_height(PANEL_H).move_to(PANEL_C)
        frame = Rectangle(width=PANEL_W, height=PANEL_H, color=GREY_D, stroke_width=1.5).move_to(PANEL_C)

        eq = MathTex(r"\theta(\alpha)", "=", r"(1-\alpha)\,", r"\theta_A", "+", r"\alpha\,", r"\theta_B", font_size=40)
        eq.set_color_by_tex(r"\theta_A", BLUE).set_color_by_tex(r"\theta_B", ORANGE)
        eq.to_edge(UP, buff=0.35)
        caption = Text("illustrative: the real landscape has 466,698 dimensions", font_size=17, color=GREY_B)
        caption.next_to(frame, DOWN, buff=0.22).align_to(frame, LEFT)

        axes = Axes(x_range=[0, 1, 0.5], y_range=[0, 2.5, 1], x_length=4.3, y_length=3.4,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 20},
                    tips=False).move_to([4.45, -0.45, 0])
        ax_title = Text("loss along the line", font_size=22).next_to(axes, UP, buff=0.3)
        x_lab = MathTex(r"\alpha", font_size=30).next_to(axes.x_axis, DOWN, buff=0.45)
        y_lab = Text("test loss", font_size=18, color=GREY_B).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.4)

        a_dot = Dot(A_POS, radius=0.11, color=BLUE)
        b_dot = Dot(B_POS, radius=0.11, color=ORANGE)
        a_lab = MathTex(r"\theta_A", font_size=34, color=BLUE).next_to(a_dot, UP, buff=0.12)
        a_lab.add_background_rectangle(opacity=0.6)
        b_lab = always_redraw(lambda: MathTex(r"\theta_B" if b_dot.get_center()[0] > PANEL_C[0] else r"P\theta_B",
                                              font_size=34, color=ORANGE)
                              .add_background_rectangle(opacity=0.6).next_to(b_dot, DOWN, buff=0.12))
        chord = always_redraw(lambda: Line(a_dot.get_center(), b_dot.get_center(), color=YELLOW, stroke_width=4))

        alpha = ValueTracker(0.0)   # traveller on the first (naive) line
        alpha2 = ValueTracker(0.0)  # traveller on the second (aligned) line
        vis = ValueTracker(0.0)     # traveller visibility
        hill_op = ValueTracker(1.0)  # dims the naive curve once B is permuted

        def traveller_pos():
            a = alpha2.get_value() if alpha2.get_value() > 0 else alpha.get_value()
            return a_dot.get_center() + a * (b_dot.get_center() - a_dot.get_center())

        traveller = always_redraw(lambda: Dot(traveller_pos(), radius=0.09, color=WHITE)
                                  .set_opacity(vis.get_value()))
        hill_curve = always_redraw(lambda: axes.plot(hill, x_range=[0, max(alpha.get_value(), 1e-3)],
                                                     color=YELLOW, stroke_width=4)
                                   .set_stroke(opacity=hill_op.get_value()))
        bump_curve = always_redraw(lambda: axes.plot(bump, x_range=[0, max(alpha2.get_value(), 1e-3)],
                                                     color=GREEN, stroke_width=4)
                                   .set_stroke(opacity=1.0 if alpha2.get_value() > 0.002 else 0.0))

        b_naive = MathTex(r"\mathcal{B} = 2.03", font_size=30, color=YELLOW).move_to(axes.c2p(0.5, 2.45))
        b_aligned = MathTex(r"\mathcal{B} = 0.21", font_size=30, color=GREEN).move_to(axes.c2p(0.5, 0.65))
        permute_arrow = DashedVMobject(CurvedArrow(B_POS + 0.15 * UP, PB_POS + 0.15 * UP, angle=0.9,
                                                   color=ORANGE, stroke_width=3), num_dashes=24)
        p_lab = MathTex("P", font_size=34, color=ORANGE).move_to(to_screen((0.0, 2.35)))
        p_lab.add_background_rectangle(opacity=0.6)

        # frame 0 = final frame: landscape, both nets, the chord, empty axes
        self.add(img, frame, eq, caption, axes, ax_title, x_lab, y_lab, chord, a_dot, b_dot, a_lab, b_lab,
                 hill_curve, bump_curve, traveller)
        self.wait(0.3)

        # 1) walk the naive line: the loss climbs over the ridge
        self.play(vis.animate.set_value(1.0), run_time=0.2)
        self.play(alpha.animate.set_value(1.0), run_time=2.3, rate_func=smooth)
        self.play(FadeIn(b_naive), vis.animate.set_value(0.0), run_time=0.4)

        # 2) permute B into A's copy of the valley
        self.play(FadeIn(permute_arrow), FadeIn(p_lab), hill_op.animate.set_value(0.35), run_time=0.4)
        self.play(MoveAlongPath(b_dot, ArcBetweenPoints(B_POS, PB_POS, angle=0.9)), run_time=1.2, rate_func=smooth)

        # 3) walk the aligned line: it stays in the valley
        self.play(vis.animate.set_value(1.0), run_time=0.2)
        self.play(alpha2.animate.set_value(1.0), run_time=1.6, rate_func=smooth)
        self.play(FadeIn(b_aligned), vis.animate.set_value(0.0), run_time=0.4)
        self.wait(0.6)

        # 4) reset to frame 0 so the GIF loops
        self.play(FadeOut(b_aligned), FadeOut(b_naive), FadeOut(permute_arrow), FadeOut(p_lab),
                  alpha.animate.set_value(0.0), alpha2.animate.set_value(0.0), hill_op.animate.set_value(1.0),
                  MoveAlongPath(b_dot, ArcBetweenPoints(PB_POS, B_POS, angle=-0.9)),
                  run_time=0.9, rate_func=smooth)
        self.wait(0.2)
