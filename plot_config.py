"""Figure sizes, colours and the matplotlib style shared by every script."""

import matplotlib.pyplot as plt
import numpy as np
from bayrnr.content import SPECIAL_COLOUR

COLOR_TOP = 0.95


class PlotConfig:
    def __init__(self):
        self.style = "stylesheet.mplstyle"
        self.fig_width = 246.0 / 72.27
        self.fig_width_2 = 510.0 / 72.27
        self.fig_height = self.fig_width / 1.618
        self.fig_height_2 = self.fig_width_2 / 1.618
        self.colormap = plt.cm.viridis
        self.colors = [self.colormap(x) for x in np.linspace(0, COLOR_TOP, 8)]
        self.colormap2 = plt.cm.magma
        self.color_dw = SPECIAL_COLOUR   # BayRNR's colour for the DW
        self.color_lr = "#e08b00"

    def apply_style(self):
        plt.style.use(self.style)
