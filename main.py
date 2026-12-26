
import tkinter as tk
from tkinter import ttk
import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Ellipse


# ============================================================
# 1. DASHBOARD COLORS
# ============================================================

BG = "#F5F6F8"
WHITE = "#FFFFFF"
DARK = "#173B4B"
TEXT = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"

BLUE = "#1684BD"
ORANGE = "#EF982F"
GREEN = "#16A34A"


# ============================================================
# 2. DATASET SELECTION
# ============================================================

DATASETS = [
    "Linear",
    "Gaussian",
    "Overlapping Gaussian",
    "Imbalanced Gaussian",
    "Circle",
    "Double Ring",
    "XOR",
    "Spiral",
    "Double Moon",
    "Checkerboard",
    "Sine Wave",
    "Cosine Wave",
    "Diagonal Stripes",
    "Vertical Stripes",
    "Horizontal Stripes",
    "Diamond",
    "Square",
    "Ellipse",
    "Star",
    "Flower"
]


# ============================================================
# 3. DATASET GENERATOR
# ============================================================

def make_dataset(name, rng, n=600, noise=10):

    y = np.repeat(
        [0., 1.],
        [n // 2, n - n // 2]
    )

    x = rng.uniform(-2.65, 2.65, (n, 2))

    a, b = x.T

    rad = np.hypot(a, b)
    theta = np.arctan2(b, a)

    if name == "Spiral":

        rad = np.concatenate([
            np.linspace(.05, 2.65, n // 2),
            np.linspace(.05, 2.65, n - n // 2)
        ])

        t = rad * 2.2 + y * np.pi

        x = np.column_stack([
            rad * np.cos(t),
            rad * np.sin(t)
        ])

    elif name == "Double Moon":

        t = rng.uniform(0, np.pi, n)

        x = np.column_stack([
            np.where(
                y == 0,
                np.cos(t) - .5,
                .5 - np.cos(t)
            ),
            np.where(
                y == 0,
                np.sin(t) - .25,
                .25 - np.sin(t)
            )
        ]) * 1.5

    elif name in [
        "Gaussian",
        "Overlapping Gaussian",
        "Imbalanced Gaussian"
    ]:

        if name == "Imbalanced Gaussian":

            y = (rng.random(n) < .15).astype(float)

        spread = (
            .85 if name == "Overlapping Gaussian"
            else .48
        )

        separation = (
            .55 if name == "Overlapping Gaussian"
            else 1.1
        )

        x = (
            rng.normal(0, spread, (n, 2))
            + (2 * y[:, None] - 1) * separation
        )

    elif name == "Circle":

        t = rng.uniform(0, 2 * np.pi, n)

        rad = np.where(
            y == 0,
            rng.uniform(.1, 1.1, n),
            rng.uniform(1.65, 2.65, n)
        )

        x = np.column_stack([
            rad * np.cos(t),
            rad * np.sin(t)
        ])

    else:

        rules = {

            "Linear":
                a + b > 0,

            "Double Ring":
                (rad > .85) & (rad < 1.85),

            "XOR":
                a * b > 0,

            "Checkerboard":
                (np.floor(a + 3)
                 + np.floor(b + 3)) % 2 == 0,

            "Sine Wave":
                b > np.sin(2 * a),

            "Cosine Wave":
                b > np.cos(2 * a),

            "Diagonal Stripes":
                np.sin(2.5 * (a + b)) > 0,

            "Vertical Stripes":
                np.sin(3 * a) > 0,

            "Horizontal Stripes":
                np.sin(3 * b) > 0,

            "Diamond":
                np.abs(a) + np.abs(b) < 2.3,

            "Square":
                np.maximum(
                    np.abs(a),
                    np.abs(b)
                ) < 1.65,

            "Ellipse":
                (a / 2.2) ** 2
                + (b / 1.25) ** 2 < 1,

            "Star":
                rad < 1.55 + .65 * np.cos(5 * theta),

            "Flower":
                rad < 1.65 + .55 * np.cos(6 * theta)
        }

        y = rules[name].astype(float)

    x += rng.normal(
        0,
        noise / 100,
        (n, 2)
    )

    return np.clip(x, -2.99, 2.99), y


# ============================================================
# 4. MAIN APPLICATION
# ============================================================

class Playground:

    def __init__(self, root):

        self.root = root

        root.title(
            "Neural Network Playground V3"
        )

        root.geometry("1500x850")
        root.minsize(1100, 700)
        root.configure(bg=BG)

        try:
            root.state("zoomed")
        except tk.TclError:
            pass

        self.rng = np.random.default_rng(42)

        self.running = False

        # INITIAL HIDDEN LAYERS
        self.widths = [4, 4, 4]

        self.epoch = 0

        self.architecture_buttons = []

        self.grid_size = 50

        self.cmap = LinearSegmentedColormap.from_list(
            "classes",
            [ORANGE, "#F5F5F5", BLUE]
        )

        self.style = ttk.Style()

        self.style.theme_use("clam")

        self.style.configure(
            "TFrame",
            background=BG
        )

        self.style.configure(
            "TLabel",
            background=BG,
            foreground=TEXT,
            font=("Arial", 10)
        )

        self.style.configure(
            "TCheckbutton",
            background=BG,
            foreground=TEXT
        )

        self.style.configure(
            "TButton",
            font=("Arial", 10),
            padding=5
        )

        # ====================================================
        # HEADER
        # ====================================================

        header = tk.Frame(
            root,
            bg=DARK,
            height=85
        )

        header.pack(fill="x")

        tk.Label(
            header,
            text="NEURAL NETWORK SIMULATOR",
            bg=DARK,
            fg=WHITE,
            font=("Arial", 24, "bold")
        ).pack(pady=(12, 3))

        tk.Label(
            header,
            text=(
                "Interactive Deep Learning Architecture"
                "  |  Classification Simulator"
            ),
            bg=DARK,
            fg="#B8DCE8",
            font=("Arial", 11)
        ).pack(pady=(0, 12))

        # ====================================================
        # TOP TRAINING CONTROLS
        # ====================================================

        top = ttk.Frame(
            root,
            padding=10
        )

        top.pack(fill="x")

        self.play = ttk.Button(
            top,
            text="▶ Play",
            command=self.toggle
        )

        self.play.pack(
            side="left",
            padx=4
        )

        ttk.Button(
            top,
            text="Step",
            command=self.step
        ).pack(side="left", padx=4)

        ttk.Button(
            top,
            text="Reset",
            command=self.reset
        ).pack(side="left", padx=4)

        self.status = ttk.Label(
            top,
            text="Epoch: 000,000",
            font=("Arial", 14, "bold")
        )

        self.status.pack(
            side="left",
            padx=18
        )

        # ====================================================
        # HYPERPARAMETERS
        # ====================================================

        self.lr = tk.StringVar(value="0.03")
        self.act = tk.StringVar(value="Tanh")
        self.reg = tk.StringVar(value="None")
        self.rate = tk.StringVar(value="0.001")

        settings = [

            (
                "Learning Rate",
                self.lr,
                [
                    "0.001",
                    "0.003",
                    "0.01",
                    "0.03",
                    "0.1",
                    "0.3",
                    "1.0"
                ]
            ),

            (
                "Activation",
                self.act,
                [
                    "ReLU",
                    "Tanh",
                    "Sigmoid",
                    "Linear"
                ]
            ),

            (
                "Regularization",
                self.reg,
                [
                    "None",
                    "L1",
                    "L2"
                ]
            ),

            (
                "Reg. Rate",
                self.rate,
                [
                    "0.0001",
                    "0.001",
                    "0.01",
                    "0.1"
                ]
            )
        ]

        for label, var, values in settings:

            frame = ttk.Frame(top)

            frame.pack(
                side="left",
                padx=12
            )

            ttk.Label(
                frame,
                text=label
            ).pack(anchor="w")

            combo = ttk.Combobox(
                frame,
                textvariable=var,
                values=values,
                state="readonly",
                width=13
            )

            combo.pack()

            if label == "Activation":

                combo.bind(
                    "<<ComboboxSelected>>",
                    lambda event: self.reset()
                )

        # ====================================================
        # MAIN DASHBOARD
        # ====================================================

        body = ttk.Frame(
            root,
            padding=10
        )

        body.pack(
            fill="both",
            expand=True
        )

        side = ttk.Frame(
            body,
            padding=8
        )

        side.pack(
            side="left",
            fill="y"
        )

        # ====================================================
        # DATASET CONTROLS
        # ====================================================

        ttk.Label(
            side,
            text="DATA",
            font=("Arial", 13, "bold")
        ).pack(anchor="w")

        ttk.Label(
            side,
            text="Select a dataset"
        ).pack(
            anchor="w",
            pady=(5, 2)
        )

        self.dataset = tk.StringVar(
            value="Spiral"
        )

        selector = ttk.Combobox(
            side,
            textvariable=self.dataset,
            values=DATASETS,
            state="readonly",
            width=23,
            height=20
        )

        selector.pack(
            anchor="w",
            pady=4
        )

        selector.bind(
            "<<ComboboxSelected>>",
            lambda event: self.generate()
        )

        ttk.Label(
            side,
            text="600 Synthetic Observations"
        ).pack(anchor="w")

        self.noise = tk.IntVar(value=10)
        self.split = tk.IntVar(value=20)
        self.batch = tk.IntVar(value=30)

        data_settings = [

            ("Noise (%)", self.noise, 0, 50),

            ("Test Data (%)", self.split, 10, 50),

            ("Batch Size", self.batch, 1, 100)
        ]

        for label, var, minimum, maximum in data_settings:

            ttk.Label(
                side,
                text=label
            ).pack(
                anchor="w",
                pady=(8, 0)
            )

            tk.Scale(
                side,
                variable=var,
                from_=minimum,
                to=maximum,
                orient="horizontal",
                length=170,
                bg=BG,
                fg=TEXT,
                highlightthickness=0,
                troughcolor=BORDER,
                activebackground=BLUE
            ).pack()

        ttk.Button(
            side,
            text="Regenerate Data",
            command=self.generate
        ).pack(pady=8)

        ttk.Separator(
            side,
            orient="horizontal"
        ).pack(
            fill="x",
            pady=8
        )

        # ====================================================
        # FEATURE ENGINEERING
        # ====================================================

        ttk.Label(
            side,
            text="INPUT FEATURES",
            font=("Arial", 12, "bold")
        ).pack(anchor="w")

        self.features = [

            tk.BooleanVar(value=i < 2)

            for i in range(7)
        ]

        self.names = [
            "X1",
            "X2",
            "X1²",
            "X2²",
            "X1 × X2",
            "sin(X1)",
            "sin(X2)"
        ]

        for name, var in zip(
                self.names,
                self.features
        ):

            ttk.Checkbutton(
                side,
                text=name,
                variable=var,
                command=self.feature_change
            ).pack(anchor="w")

        ttk.Separator(
            side,
            orient="horizontal"
        ).pack(
            fill="x",
            pady=8
        )

        # ====================================================
        # OUTPUT OPTIONS
        # ====================================================

        self.showtest = tk.BooleanVar(value=True)
        self.discrete = tk.BooleanVar(value=False)

        ttk.Checkbutton(
            side,
            text="Show Test Data",
            variable=self.showtest,
            command=self.draw
        ).pack(anchor="w")

        ttk.Checkbutton(
            side,
            text="Discretize Output",
            variable=self.discrete,
            command=self.draw
        ).pack(anchor="w")

        # ====================================================
        # NETWORK AREA
        # ====================================================

        main = ttk.Frame(body)

        main.pack(
            side="left",
            fill="both",
            expand=True
        )

        # ====================================================
        # ADD / REMOVE HIDDEN LAYERS
        # ====================================================

        layer_controls = ttk.Frame(main)

        layer_controls.pack(
            fill="x",
            pady=(0, 8)
        )

        self.add_layer_button = ttk.Button(
            layer_controls,
            text="+ Hidden Layer",
            command=lambda: self.change_layers(1)
        )

        self.add_layer_button.pack(
            side="left",
            padx=4
        )

        self.remove_layer_button = ttk.Button(
            layer_controls,
            text="− Hidden Layer",
            command=lambda: self.change_layers(-1)
        )

        self.remove_layer_button.pack(
            side="left",
            padx=4
        )

        self.layer_status = ttk.Label(
            layer_controls,
            text="",
            font=("Arial", 12, "bold")
        )

        self.layer_status.pack(
            side="left",
            padx=20
        )

        self.parameter_status = ttk.Label(
            layer_controls,
            text=""
        )

        self.parameter_status.pack(
            side="right",
            padx=10
        )

        # ====================================================
        # MATPLOTLIB DASHBOARD
        # ====================================================

        self.fig = Figure(
            figsize=(13, 7),
            facecolor=BG
        )

        gs = self.fig.add_gridspec(

            2,
            2,

            width_ratios=[2.5, 1],

            height_ratios=[1, 2.5],

            left=.025,
            right=.95,
            bottom=.10,
            top=.94,

            wspace=.24,
            hspace=.45
        )

        self.net = self.fig.add_subplot(
            gs[:, 0]
        )

        self.lossax = self.fig.add_subplot(
            gs[0, 1]
        )

        self.out = self.fig.add_subplot(
            gs[1, 1]
        )

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=main
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        # CLICKABLE NEURON BUTTONS

        self.canvas.mpl_connect(
            "button_press_event",
            self.architecture_click
        )

        # DECISION BOUNDARY GRID

        axis = np.linspace(
            -3,
            3,
            self.grid_size
        )

        self.grid = np.stack(
            np.meshgrid(axis, axis),
            axis=-1
        ).reshape(-1, 2)

        self.generate()

        root.after(
            100,
            self.loop
        )

    # ========================================================
    # 5. ADD / REMOVE HIDDEN LAYERS
    # ========================================================

    def change_layers(self, change):

        if change > 0 and len(self.widths) < 6:

            self.widths.append(4)

        elif change < 0 and len(self.widths) > 1:

            self.widths.pop()

        else:

            return

        self.reset()

    # ========================================================
    # 6. ADD / REMOVE INDIVIDUAL NEURONS
    # ========================================================

    def resize(self, layer, change):

        old = self.widths[layer]

        new = max(
            1,
            min(8, old + change)
        )

        if new == old:
            return

        self.widths[layer] = new

        self.reset()

    # ========================================================
    # 7. CLICKABLE ARCHITECTURE CONTROLS
    # ========================================================

    def architecture_click(self, event):

        if event.inaxes != self.net:
            return

        if event.xdata is None:
            return

        if event.ydata is None:
            return

        if event.button != 1:
            return

        for x, y, layer, change in self.architecture_buttons:

            if (
                abs(event.xdata - x) <= .17
                and abs(event.ydata - y) <= .24
            ):

                self.resize(layer, change)

                return

    # ========================================================
    # 8. DRAW PLUS AND MINUS BUTTONS
    # ========================================================

    def draw_architecture_controls(self):

        ax = self.net

        self.architecture_buttons = []

        for i, neurons in enumerate(self.widths):

            x = i + 1
            y = 9.20

            for offset, symbol, change in [

                (-.19, "+", 1),

                (.19, "−", -1)

            ]:

                enabled = (

                    neurons < 8
                    if change > 0
                    else neurons > 1
                )

                button = Ellipse(

                    (x + offset, y),

                    width=.32,

                    height=.45,

                    facecolor=(
                        "#DCE5EB"
                        if enabled
                        else "#EEEEEE"
                    ),

                    edgecolor="none",

                    zorder=10
                )

                ax.add_patch(button)

                ax.text(

                    x + offset,
                    y,

                    symbol,

                    ha="center",
                    va="center",

                    fontsize=13,

                    color=(
                        DARK
                        if enabled
                        else "#B8B8B8"
                    ),

                    zorder=11
                )

                if enabled:

                    self.architecture_buttons.append(
                        (
                            x + offset,
                            y,
                            i,
                            change
                        )
                    )

            # NUMBER OF NEURONS

            ax.text(

                x,
                8.73,

                f"{neurons} neurons",

                ha="center",
                va="center",

                fontsize=8.5,

                color=TEXT,

                fontweight="bold"
            )

            # LAYER NAME

            ax.text(

                x,
                9.70,

                f"Layer {i + 1}",

                ha="center",
                va="center",

                fontsize=9,

                color=MUTED
            )

    # ========================================================
    # 9. FEATURE ENGINEERING
    # ========================================================

    def feature_change(self):

        if not any(
                v.get()
                for v in self.features
        ):

            self.features[0].set(True)

        self.reset()

    def transform(self, x):

        a, b = x.T

        all_features = np.column_stack([

            a,

            b,

            a * a / 3,

            b * b / 3,

            a * b / 3,

            np.sin(a),

            np.sin(b)
        ])

        return all_features[:, [

            v.get()

            for v in self.features
        ]]

    # ========================================================
    # 10. GENERATE TRAIN AND TEST DATA
    # ========================================================

    def generate(self):

        self.running = False

        n = 600

        x, y = make_dataset(

            self.dataset.get(),

            self.rng,

            n,

            self.noise.get()
        )

        indices = self.rng.permutation(n)

        k = int(
            n * (100 - self.split.get()) / 100
        )

        self.xtr = x[indices[:k]]

        self.ytr = y[indices[:k], None]

        self.xte = x[indices[k:]]

        self.yte = y[indices[k:], None]

        self.reset()

    # ========================================================
    # 11. INITIALIZE NEURAL NETWORK
    # ========================================================

    def reset(self):

        self.running = False

        self.play.configure(
            text="▶ Play"
        )

        self.epoch = 0

        self.hist = []

        input_count = sum(

            v.get()

            for v in self.features
        )

        sizes = (
            [input_count]
            + self.widths
            + [1]
        )

        # INITIAL WEIGHTS

        self.W = []

        for i, (a, b) in enumerate(
                zip(sizes, sizes[1:])
        ):

            if (
                self.act.get() == "ReLU"
                and i < len(sizes) - 2
            ):

                scale = np.sqrt(2 / a)

            else:

                scale = np.sqrt(2 / (a + b))

            self.W.append(

                self.rng.normal(
                    0,
                    scale,
                    (a, b)
                )
            )

        # INITIAL BIASES

        self.B = [

            np.zeros((1, b))

            for b in sizes[1:]
        ]

        self.record()

        self.draw()

    # ========================================================
    # 12. ACTIVATION FUNCTIONS
    # ========================================================

    @staticmethod
    def sigmoid(z):

        return 1 / (

            1 + np.exp(
                -np.clip(z, -60, 60)
            )
        )

    def activation(self, z):

        name = self.act.get()

        if name == "ReLU":

            return np.maximum(z, 0)

        elif name == "Tanh":

            return np.tanh(z)

        elif name == "Sigmoid":

            return self.sigmoid(z)

        else:

            return z

    # ========================================================
    # 13. ACTIVATION DERIVATIVES
    # ========================================================

    def derivative(self, z, a):

        name = self.act.get()

        if name == "ReLU":

            return (z > 0).astype(float)

        elif name == "Tanh":

            return 1 - a * a

        elif name == "Sigmoid":

            return a * (1 - a)

        else:

            return np.ones_like(z)

    # ========================================================
    # 14. FORWARD PROPAGATION
    # ========================================================

    def forward(self, x):

        A = [self.transform(x)]

        Z = []

        for i, (w, b) in enumerate(
                zip(self.W, self.B)
        ):

            z = A[-1] @ w + b

            Z.append(z)

            if i == len(self.W) - 1:

                A.append(
                    self.sigmoid(z)
                )

            else:

                A.append(
                    self.activation(z)
                )

        return A, Z

    # ========================================================
    # 15. BINARY CROSS-ENTROPY LOSS
    # ========================================================

    def calculate_loss(self, x, y):

        z = self.forward(x)[1][-1]

        return float(

            np.mean(
                np.logaddexp(0, z)
                - y * z
            )
        )

    def record(self):

        training_loss = self.calculate_loss(
            self.xtr,
            self.ytr
        )

        testing_loss = self.calculate_loss(
            self.xte,
            self.yte
        )

        self.hist.append(

            (
                training_loss,
                testing_loss
            )
        )

    # ========================================================
    # 16. BACKPROPAGATION
    # ========================================================

    def train_epoch(self):

        order = self.rng.permutation(
            len(self.xtr)
        )

        batch_size = self.batch.get()

        lr = float(self.lr.get())

        lam = float(self.rate.get())

        for start in range(
                0,
                len(order),
                batch_size
        ):

            ix = order[
                start:start + batch_size
            ]

            # FORWARD PROPAGATION

            A, Z = self.forward(
                self.xtr[ix]
            )

            # OUTPUT ERROR

            delta = (

                A[-1] - self.ytr[ix]

            ) / len(ix)

            grad_w = []

            grad_b = []

            # BACKPROPAGATION

            for i in reversed(
                    range(len(self.W))
            ):

                w = self.W[i]

                g = A[i].T @ delta

                # L2 REGULARIZATION

                if self.reg.get() == "L2":

                    g += lam * w

                # L1 REGULARIZATION

                elif self.reg.get() == "L1":

                    g += lam * np.sign(w)

                grad_w.append(g)

                grad_b.append(

                    delta.sum(
                        axis=0,
                        keepdims=True
                    )
                )

                if i > 0:

                    delta = (

                        delta @ w.T

                    ) * self.derivative(

                        Z[i - 1],

                        A[i]
                    )

            # GRADIENT DESCENT

            for i, (gw, gb) in enumerate(

                    zip(

                        reversed(grad_w),

                        reversed(grad_b)
                    )
            ):

                self.W[i] -= (

                    lr * np.clip(gw, -10, 10)
                )

                self.B[i] -= (

                    lr * np.clip(gb, -10, 10)
                )

        self.epoch += 1

        self.record()

    # ========================================================
    # 17. TRAINING CONTROLS
    # ========================================================

    def toggle(self):

        self.running = not self.running

        self.play.configure(

            text=(
                "Ⅱ Pause"
                if self.running
                else "▶ Play"
            )
        )

    def step(self):

        self.running = False

        self.play.configure(
            text="▶ Play"
        )

        self.train_epoch()

        self.draw()

    def loop(self):

        if self.running:

            for _ in range(3):

                self.train_epoch()

            self.draw()

        self.root.after(
            100,
            self.loop
        )

    # ========================================================
    # 18. DRAW NEURAL NETWORK
    # ========================================================

    def draw(self):

        A, _ = self.forward(
            self.grid
        )

        ax = self.net

        ax.clear()

        ax.set_facecolor(BG)

        ax.axis("off")

        ax.set_xlim(
            -.85,
            len(A) - .35
        )

        ax.set_ylim(
            -.70,
            10.15
        )

        ax.set_title(

            "LIVE NEURAL NETWORK ARCHITECTURE",

            fontsize=13,

            fontweight="bold",

            color=DARK,

            pad=12
        )

        # NEURON POSITIONS

        positions = [

            [

                (
                    i,
                    4 + (n - 1) / 2 - j
                )

                for j in range(n)
            ]

            for i, n in enumerate(

                [
                    a.shape[1]

                    for a in A
                ]
            )
        ]

        # ====================================================
        # 19. LIVE WEIGHT CONNECTIONS
        # ====================================================

        for i, w in enumerate(self.W):

            segments = []

            colors = []

            widths = []

            for j, p in enumerate(
                    positions[i]
            ):

                for k, q in enumerate(
                        positions[i + 1]
                ):

                    value = w[j, k]

                    segments.append([p, q])

                    colors.append(

                        BLUE
                        if value >= 0
                        else ORANGE
                    )

                    widths.append(

                        .20 + min(abs(value), 3) * .85
                    )

            ax.add_collection(

                LineCollection(

                    segments,

                    colors=colors,

                    linewidths=widths,

                    alpha=.45,

                    zorder=1
                )
            )

        # ====================================================
        # 20. FEATURE LABELS
        # ====================================================

        names = [

            name

            for name, selected in zip(

                self.names,

                self.features
            )

            if selected.get()
        ]

        ax.text(

            0,
            9.70,

            "FEATURES",

            ha="center",

            fontsize=9,

            fontweight="bold",

            color=DARK
        )

        ax.text(

            len(A) - 1,
            9.70,

            "OUTPUT",

            ha="center",

            fontsize=9,

            fontweight="bold",

            color=DARK
        )

        # ====================================================
        # 21. LIVE NEURON ACTIVATION MAPS
        # ====================================================

        for i, layer in enumerate(positions):

            for j, (x, y) in enumerate(layer):

                values = A[i][:, j].reshape(

                    self.grid_size,

                    self.grid_size
                )

                if i == len(A) - 1:

                    values = values * 2 - 1

                else:

                    values = values / max(

                        1e-8,

                        np.max(np.abs(values))
                    )

                ax.imshow(

                    values,

                    extent=[

                        x - .20,

                        x + .20,

                        y - .28,

                        y + .28
                    ],

                    origin="lower",

                    cmap=self.cmap,

                    vmin=-1,

                    vmax=1,

                    aspect="auto",

                    interpolation="bilinear",

                    zorder=3
                )

                ax.add_patch(

                    Rectangle(

                        (x - .20, y - .28),

                        .40,

                        .56,

                        fill=False,

                        edgecolor=TEXT,

                        linewidth=.8,

                        zorder=4
                    )
                )

                if i == 0:

                    ax.text(

                        x - .25,

                        y,

                        names[j],

                        ha="right",

                        va="center",

                        fontsize=9,

                        color=TEXT
                    )

        # ====================================================
        # 22. INDIVIDUAL NEURON CONTROLS
        # ====================================================

        self.draw_architecture_controls()

        # CONNECTION LEGEND

        center = (len(A) - 1) / 2

        ax.text(

            center,

            -.15,

            "Blue: Positive Weights",

            ha="center",

            fontsize=9,

            color=BLUE
        )

        ax.text(

            center,

            -.45,

            "Orange: Negative Weights",

            ha="center",

            fontsize=9,

            color=ORANGE
        )

        # ====================================================
        # 23. TRAINING AND TESTING LOSS
        # ====================================================

        self.lossax.clear()

        h = np.asarray(self.hist)

        self.lossax.set_facecolor(WHITE)

        self.lossax.plot(

            h[:, 0],

            label="Training",

            color=BLUE,

            linewidth=1.8
        )

        self.lossax.plot(

            h[:, 1],

            label="Testing",

            color=ORANGE,

            linewidth=1.8
        )

        self.lossax.set_title(

            "TRAINING PERFORMANCE",

            fontsize=10,

            fontweight="bold",

            color=DARK,

            pad=10
        )

        self.lossax.set_xlabel(

            "Epoch",

            fontsize=8,

            color=TEXT
        )

        self.lossax.set_ylabel(

            "BCE Loss",

            fontsize=8,

            color=TEXT
        )

        self.lossax.set_xlim(

            0,

            max(10, self.epoch)
        )

        self.lossax.set_ylim(bottom=0)

        self.lossax.legend(

            fontsize=8,

            frameon=False
        )

        self.lossax.tick_params(

            labelsize=8,

            colors=MUTED
        )

        self.lossax.grid(alpha=.15)

        for spine in self.lossax.spines.values():

            spine.set_color(BORDER)

        # ====================================================
        # 24. LIVE DECISION BOUNDARY
        # ====================================================

        self.out.clear()

        probabilities = A[-1].reshape(

            self.grid_size,

            self.grid_size
        )

        if self.discrete.get():

            probabilities = (

                probabilities >= .5

            ).astype(float)

        self.out.imshow(

            probabilities,

            extent=[-3, 3, -3, 3],

            origin="lower",

            cmap=self.cmap,

            vmin=0,

            vmax=1,

            alpha=.80,

            interpolation=(
                "nearest"
                if self.discrete.get()
                else "bilinear"
            )
        )

        colors = [ORANGE, BLUE]

        # TRAINING AND TEST DATA

        for c in [0, 1]:

            mask = self.ytr[:, 0] == c

            self.out.scatter(

                *self.xtr[mask].T,

                c=colors[c],

                s=13,

                edgecolors="#555555",

                linewidths=.3
            )

            if self.showtest.get():

                mask = self.yte[:, 0] == c

                self.out.scatter(

                    *self.xte[mask].T,

                    facecolors="none",

                    edgecolors=colors[c],

                    s=27,

                    linewidths=1
                )

        # ====================================================
        # 25. ACCURACY
        # ====================================================

        test_predictions = (

            self.forward(
                self.xte
            )[0][-1] >= .5
        )

        accuracy = np.mean(

            test_predictions == self.yte
        )

        self.out.set_title(

            f"{self.dataset.get()}\n"

            f"Test Accuracy: {accuracy:.1%}",

            fontsize=10,

            fontweight="bold",

            color=DARK,

            pad=10
        )

        self.out.set_xlim(-3, 3)

        self.out.set_ylim(-3, 3)

        self.out.set_xlabel(

            "Feature X1",

            fontsize=9
        )

        self.out.set_ylabel(

            "Feature X2",

            fontsize=9
        )

        self.out.tick_params(

            labelsize=8,

            colors=MUTED
        )

        for spine in self.out.spines.values():

            spine.set_color(BORDER)

        # ====================================================
        # 26. UPDATE DASHBOARD METRICS
        # ====================================================

        self.status.configure(

            text=f"Epoch: {self.epoch:07,d}"
        )

        self.layer_status.configure(

            text=(
                f"{len(self.widths)} HIDDEN LAYERS"
                f"  |  {sum(self.widths)} NEURONS"
            )
        )

        total_parameters = (

            sum(w.size for w in self.W)

            + sum(b.size for b in self.B)
        )

        self.parameter_status.configure(

            text=f"Trainable Parameters: {total_parameters}"
        )

        self.add_layer_button.configure(

            state=(
                "normal"
                if len(self.widths) < 6
                else "disabled"
            )
        )

        self.remove_layer_button.configure(

            state=(
                "normal"
                if len(self.widths) > 1
                else "disabled"
            )
        )

        # LOSS METRICS BELOW DECISION BOUNDARY

        self.out.text(

            .5,

            -.23,

            f"Train Loss: {h[-1, 0]:.4f}"

            f"  |  Test Loss: {h[-1, 1]:.4f}",

            transform=self.out.transAxes,

            ha="center",

            fontsize=8,

            color=TEXT
        )

        self.canvas.draw_idle()


# ============================================================
# 27. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = Playground(root)

    root.mainloop()
