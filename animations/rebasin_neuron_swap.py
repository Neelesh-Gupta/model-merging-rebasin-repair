"""rebasin-neuron-swap: Hungarian matching picks one cell per row/column of S_l, B's neurons slide into
A's order, the connecting lines uncross, and the loss along the line shrinks (barrier 2.03 -> 0.21, cells 3 and 5)."""
from manim import *
import numpy as np

config.background_color = "#0f1117"

FEATURES = [RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE]       # A's neurons, top to bottom
B_ORDER = [3, 5, 0, 4, 1, 2]                                  # B's slot j holds feature B_ORDER[j]
YS = [2.0 - 0.82 * i for i in range(6)]
XA, XB = -6.0, -4.1

rng = np.random.default_rng(3)
S = rng.uniform(0.05, 0.35, (6, 6))                           # rows: A neurons, cols: B neurons (slot order)
for j, f in enumerate(B_ORDER):
    S[f, j] = rng.uniform(0.85, 1.0)                          # same feature -> high similarity


def hill(a: float) -> float:
    return 0.10 + 2.03 * np.sin(np.pi * a) ** 2


def bump(a: float) -> float:
    return 0.10 + 0.21 * np.sin(np.pi * a) ** 2


class RebasinNeuronSwap(Scene):
    def construct(self):
        slide = ValueTracker(0.0)   # 0 = B scrambled, 1 = B in A's order
        morph = ValueTracker(0.0)   # loss curve: 0 = naive hill, 1 = aligned bump

        eq = MathTex(r"\max_{P_\ell}\ \langle P_\ell,\ S_\ell \rangle_F", font_size=40).to_edge(UP, buff=0.3)
        title_a = Text("Model A", font_size=22).move_to([XA, 2.75, 0])
        title_b = Text("Model B", font_size=22).move_to([XB, 2.75, 0])
        layer_lab = MathTex(r"\text{layer } \ell", font_size=26, color=GREY_B).move_to([(XA + XB) / 2, -2.75, 0])

        a_nodes = VGroup(*[Circle(radius=0.22, color=WHITE, stroke_width=2).set_fill(c, 1).move_to([XA, y, 0])
                           for c, y in zip(FEATURES, YS)])

        def b_y(j: int) -> float:
            start, target = YS[j], YS[B_ORDER[j]]
            return start + (target - start) * slide.get_value()

        b_nodes = VGroup(*[Circle(radius=0.22, color=WHITE, stroke_width=2).set_fill(FEATURES[f], 1)
                           for f in B_ORDER])
        for j, node in enumerate(b_nodes):
            node.add_updater(lambda m, j=j: m.move_to([XB, b_y(j), 0]))
        b_nodes.update()

        links = always_redraw(lambda: VGroup(*[
            Line([XA + 0.22, YS[f], 0], [XB - 0.22, b_y(j), 0], color=FEATURES[f], stroke_width=3, stroke_opacity=0.8)
            for j, f in enumerate(B_ORDER)]))

        # similarity matrix S_l: rows = A neurons, columns = B neurons in B's original slots
        cell, hx, hy = 0.42, 0.15, -0.25
        heat = VGroup()
        for i in range(6):
            for j in range(6):
                sq = Square(side_length=cell, stroke_width=0.6, stroke_color=GREY_D)
                sq.set_fill(interpolate_color(ManimColor("#16213a"), ManimColor("#e8d36b"), S[i, j]), 1)
                sq.move_to([hx + (j - 2.5) * cell, hy - (i - 2.5) * cell, 0])
                heat.add(sq)
        row_keys = VGroup(*[Dot(radius=0.07, color=FEATURES[i]).move_to([hx - 3 * cell - 0.2, hy - (i - 2.5) * cell, 0])
                            for i in range(6)])
        col_keys = VGroup(*[Dot(radius=0.07, color=FEATURES[f]).move_to([hx + (j - 2.5) * cell, hy + 3 * cell + 0.2, 0])
                            for j, f in enumerate(B_ORDER)])
        heat_title = MathTex(r"S_\ell \ \text{(similarity)}", font_size=28).next_to(col_keys, UP, buff=0.25)
        rows_lab = Text("A", font_size=18, color=GREY_B).next_to(row_keys, LEFT, buff=0.15)
        cols_lab = Text("B", font_size=18, color=GREY_B).next_to(col_keys, RIGHT, buff=0.15)
        picks = [SurroundingRectangle(heat[f * 6 + j], color=WHITE, buff=0.0, stroke_width=4)
                 for j, f in enumerate(B_ORDER)]
        picks.sort(key=lambda r: -r.get_center()[1])  # light them up row by row

        axes = Axes(x_range=[0, 1, 0.5], y_range=[0, 2.5, 1], x_length=3.4, y_length=3.0,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 18},
                    tips=False).move_to([4.75, -0.5, 0])
        ax_title = Text("loss along the line", font_size=20).next_to(axes, UP, buff=0.3)
        x_lab = MathTex(r"\alpha", font_size=28).next_to(axes.x_axis, DOWN, buff=0.4)
        curve = always_redraw(lambda: axes.plot(
            lambda a: (1 - morph.get_value()) * hill(a) + morph.get_value() * bump(a), x_range=[0, 1],
            color=interpolate_color(YELLOW, GREEN, morph.get_value()), stroke_width=4))
        b_hi = MathTex(r"\mathcal{B} = 2.03", font_size=28, color=YELLOW).move_to(axes.c2p(0.5, 2.45))
        b_lo = MathTex(r"\mathcal{B} = 0.21", font_size=28, color=GREEN).move_to(axes.c2p(0.5, 0.65))
        b_hi.add_updater(lambda m: m.set_opacity(1 - morph.get_value()))
        b_lo.add_updater(lambda m: m.set_opacity(morph.get_value()))
        b_hi.update()
        b_lo.update()  # apply the opacities before the first frame

        self.add(eq, title_a, title_b, layer_lab, links, a_nodes, b_nodes, heat, row_keys, col_keys,
                 heat_title, rows_lab, cols_lab, axes, ax_title, x_lab, curve, b_hi, b_lo)
        self.wait(0.4)

        # 1) Hungarian: one cell per row and per column
        self.play(LaggedStart(*[Create(p) for p in picks], lag_ratio=0.6), run_time=2.0)
        # 2) reorder B's neurons; lines uncross, barrier shrinks
        self.play(slide.animate.set_value(1.0), morph.animate.set_value(1.0), run_time=2.0, rate_func=smooth)
        self.wait(1.2)
        # 3) back to the start so the GIF loops
        self.play(*[FadeOut(p) for p in picks], slide.animate.set_value(0.0), morph.animate.set_value(0.0),
                  run_time=1.8, rate_func=smooth)
        self.wait(0.4)
