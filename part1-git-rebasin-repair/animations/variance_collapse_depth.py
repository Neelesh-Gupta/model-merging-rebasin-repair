"""variance-collapse-depth: the merged net's pre-activation distribution narrows layer by layer
(measured aligned std ratios from cell 6), then REPAIR restores every layer to the endpoints' width (cell 7)."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

RATIOS = [0.900, 0.766, 0.680, 0.580, 0.486]   # aligned midpoint, alpha = 0.5, cell 6
XS = [-5.3, -2.65, 0.0, 2.65, 5.3]
MERGED, ENDPOINT = BLUE, GREY_B


def gauss(x: float, std: float) -> float:
    return np.exp(-0.5 * (x / std) ** 2) / (std * np.sqrt(2 * np.pi))


class VarianceCollapseDepth(Scene):
    def construct(self):
        shrink = [ValueTracker(0.0) for _ in RATIOS]
        repair = ValueTracker(0.0)

        def std_of(k: int) -> float:
            return 1 + (RATIOS[k] - 1) * shrink[k].get_value() * (1 - repair.get_value())

        eq = MathTex(r"\operatorname{Var}\!\left(\frac{z^A+z^B}{2}\right)", "=", r"\frac{1+\rho}{2}", r"\,\sigma^2",
                     r"\qquad (\sigma_A = \sigma_B = \sigma)", font_size=40).to_edge(UP, buff=0.3)
        eq[2].set_color(YELLOW)
        sub = Text("merged network at α = 0.5, after neuron matching", font_size=20, color=GREY_B).next_to(eq, DOWN, buff=0.2)

        panels = VGroup()
        for k, x in enumerate(XS):
            axes = Axes(x_range=[-3, 3, 1], y_range=[0, 0.9, 0.3], x_length=2.3, y_length=2.6,
                        axis_config={"color": GREY_D, "stroke_width": 1.5}, tips=False,
                        y_axis_config={"stroke_opacity": 0}).move_to([x, -0.2, 0])
            title = Text(f"layer {k + 1}", font_size=22).next_to(axes, UP, buff=0.2)
            ref = axes.plot(lambda v: gauss(v, 1.0), x_range=[-3, 3], color=ENDPOINT, stroke_width=2.5)
            merged = always_redraw(lambda axes=axes, k=k: axes.plot(
                lambda v: gauss(v, std_of(k)), x_range=[-3, 3], color=MERGED, stroke_width=3)
                .set_fill(MERGED, opacity=0.35).add_line_to(axes.c2p(-3, 0)))
            num = always_redraw(lambda axes=axes, k=k: DecimalNumber(std_of(k), num_decimal_places=3,
                                                                     font_size=30, color=YELLOW)
                                .next_to(axes, DOWN, buff=0.25))
            panels.add(VGroup(axes, title, ref, merged, num))

        ratio_lab = Text("std(merged) / std(endpoints)", font_size=20, color=YELLOW).move_to([0, -3.05, 0])
        legend = VGroup(
            Line(ORIGIN, 0.4 * RIGHT, color=ENDPOINT, stroke_width=3), Text("endpoints A, B", font_size=18, color=GREY_B),
            Line(ORIGIN, 0.4 * RIGHT, color=MERGED, stroke_width=5), Text("merged", font_size=18, color=GREY_B),
        ).arrange(RIGHT, buff=0.15).move_to([0, -3.55, 0])
        legend[2].shift(0.3 * RIGHT); legend[3].shift(0.3 * RIGHT)
        repair_lab = Text("REPAIR", font_size=34, color=GREEN).move_to([5.6, 2.55, 0])

        self.add(eq, sub, panels, ratio_lab, legend)
        self.wait(0.4)

        # 1) shrinkage compounds from layer 1 to layer 5
        for k in range(len(RATIOS)):
            self.play(shrink[k].animate.set_value(1.0), run_time=0.8, rate_func=smooth)
        self.wait(0.6)

        # 2) REPAIR snaps every layer back to the endpoints' width
        self.play(FadeIn(repair_lab, shift=0.2 * LEFT), run_time=0.4)
        self.play(repair.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        self.wait(1.0)

        # 3) reset trackers invisibly (repair = 1 hides shrink), then undo repair: frame matches frame 0
        for s in shrink:
            s.set_value(0.0)
        self.play(FadeOut(repair_lab), run_time=0.5)
        repair.set_value(0.0)
        self.wait(0.4)
