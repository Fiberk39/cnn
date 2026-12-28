# main.py

import customtkinter as ctk
import tkinter as tk
from pathlib import Path
import sys
import torch
from model import CNNMnistModel


def _resource_path(filename):
    bundle_dir = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    return bundle_dir / filename


class Window(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.geometry('1000x600')
        self.data = torch.zeros(1, 28, 28)

        self.grid_size = 28
        self.grid_left = 0
        self.grid_top = 0
        self.grid_pixel_size = 0
        self.cell_size = 0
        self.brush_size = 1.0
        self.edge_softness = 0.0
        self.main_frame = ctk.CTkFrame(self, fg_color='transparent')
        self.main_frame.pack(expand=True, fill='both')
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1, uniform='halves')
        self.main_frame.grid_columnconfigure(1, weight=1, uniform='halves')

        self.grid_canvas = tk.Canvas(
            self.main_frame,
            width=500,
            height=600,
            background='white',
            borderwidth=0,
            highlightthickness=0,
        )
        self.grid_canvas.grid(row=0, column=0, sticky='nsew')
        self.grid_canvas.bind('<Configure>', self._on_canvas_resize)

        self.controls = ctk.CTkFrame(self.main_frame, fg_color='transparent')
        self.controls.grid(row=0, column=1, sticky='nsew')
        self.button_panel = ctk.CTkFrame(
            self.controls,
            width=380,
            height=540,
            corner_radius=18,
        )
        self.button_panel.place(relx=0.5, rely=0.5, anchor='center')

        ctk.CTkLabel(
            self.button_panel,
            text='手写数字识别',
            font=ctk.CTkFont(size=26, weight='bold'),
        ).pack(padx=28, pady=(20, 4))
        ctk.CTkLabel(
            self.button_panel,
            text='在左侧网格中绘制一个数字',
            text_color=('gray40', 'gray70'),
        ).pack(padx=28, pady=(0, 18))
        self.brush_size_label = ctk.CTkLabel(
            self.button_panel,
            text=f'画笔粗细：{self.brush_size:.0f} 格',
        )
        self.brush_size_label.pack(padx=28, pady=(0, 4), anchor='w')
        self.brush_slider = ctk.CTkSlider(
            self.button_panel,
            from_=1,
            to=20,
            number_of_steps=19,
            command=self._set_brush_size,
        )
        self.brush_slider.set(self.brush_size)
        self.brush_slider.pack(fill='x', padx=28, pady=(0, 14))
        self.edge_label = ctk.CTkLabel(
            self.button_panel,
            text=f'边缘渐变范围：{self.edge_softness:.0%}',
        )
        self.edge_label.pack(padx=28, pady=(0, 4), anchor='w')
        self.edge_slider = ctk.CTkSlider(
            self.button_panel,
            from_=0,
            to=1,
            number_of_steps=20,
            command=self._set_edge_softness,
        )
        self.edge_slider.set(self.edge_softness)
        self.edge_slider.pack(fill='x', padx=28, pady=(0, 16))
        ctk.CTkButton(
            self.button_panel,
            text='清空矩阵',
            command=self.clear_data,
            width=300,
            height=38,
        ).pack(padx=28, pady=6)
        ctk.CTkButton(
            self.button_panel,
            text='打印数据',
            command=self.print_data,
            width=300,
            height=38,
        ).pack(padx=28, pady=6)
        ctk.CTkButton(
            self.button_panel,
            text='开始检测',
            command=self.identify,
            width=300,
            height=38,
        ).pack(padx=28, pady=(6, 12))
        self.result_label = ctk.CTkLabel(
            self.button_panel,
            text='预测结果：—',
            font=ctk.CTkFont(size=18, weight='bold'),
        )
        self.result_label.pack(padx=28, pady=(0, 16))

        self.grid_canvas.bind('<Button-1>', self._paint_cell)
        self.grid_canvas.bind('<B1-Motion>', self._paint_cell)

        self.model = CNNMnistModel()
        self.model.load_state_dict(
            torch.load(
                _resource_path('output.pth'),
                map_location='cpu',
                weights_only=True,
            )
        )
        self.model.eval()

    def _on_canvas_resize(self, event):
        self.grid_pixel_size = max(0, min(event.width, event.height) - 24)
        if self.grid_pixel_size < 1:
            return
        self.grid_left = (event.width - self.grid_pixel_size) / 2
        self.grid_top = (event.height - self.grid_pixel_size) / 2
        self.cell_size = self.grid_pixel_size / self.grid_size
        self._draw_grid()

    def _draw_grid(self):
        self.grid_canvas.delete('all')
        pixels = self.data[0].tolist()
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                x0 = self.grid_left + col * self.cell_size
                y0 = self.grid_top + row * self.cell_size
                self.grid_canvas.create_rectangle(
                    x0,
                    y0,
                    self.grid_left + (col + 1) * self.cell_size,
                    self.grid_top + (row + 1) * self.cell_size,
                    fill=self._gray_color(pixels[row][col]),
                    outline='#c3cbd6',
                    tags=('cells', f'cell-{row}-{col}'),
                )

    def _paint_cell(self, event):
        if self.cell_size <= 0:
            return
        if (self.grid_left <= event.x < self.grid_left + self.grid_pixel_size
                and self.grid_top <= event.y < self.grid_top + self.grid_pixel_size):
            center_col = (event.x - self.grid_left) / self.cell_size
            center_row = (event.y - self.grid_top) / self.cell_size
            # 让最细的画笔即使点在格子角落，也至少覆盖当前格子。
            radius = max(self.brush_size / 2, 0.72)
            edge_width = radius * self.edge_softness
            inner_radius = radius - edge_width
            first_col = max(0, int(center_col - radius - 1))
            last_col = min(self.grid_size - 1, int(center_col + radius))
            first_row = max(0, int(center_row - radius - 1))
            last_row = min(self.grid_size - 1, int(center_row + radius))

            for row in range(first_row, last_row + 1):
                for col in range(first_col, last_col + 1):
                    distance = ((col + 0.5 - center_col) ** 2
                                + (row + 0.5 - center_row) ** 2) ** 0.5
                    if distance > radius:
                        continue
                    if edge_width <= 0 or distance <= inner_radius:
                        intensity = 1.0
                    else:
                        progress = min(1.0, (distance - inner_radius) / edge_width)
                        smooth_progress = progress * progress * (3 - 2 * progress)
                        intensity = 1.0 - smooth_progress

                    old_intensity = self.data[0, row, col].item()
                    intensity = max(old_intensity, intensity)
                    self.data[0, row, col] = intensity
                    self.grid_canvas.itemconfigure(
                        f'cell-{row}-{col}',
                        fill=self._gray_color(intensity),
                    )

    def _set_brush_size(self, value):
        self.brush_size = float(value)
        self.brush_size_label.configure(text=f'画笔粗细：{self.brush_size:.0f} 格')

    def _set_edge_softness(self, value):
        self.edge_softness = float(value)
        self.edge_label.configure(text=f'边缘渐变范围：{self.edge_softness:.0%}')

    @staticmethod
    def _gray_color(intensity):
        gray = round(255 * (1 - max(0.0, min(1.0, intensity))))
        return f'#{gray:02x}{gray:02x}{gray:02x}'

    def clear_data(self):
        self.data.zero_()
        self.grid_canvas.itemconfigure('cells', fill='white')

    def print_data(self):
        print(self.data)

    def identify(self):
        print(self.data.shape)
        unsqueezed_data = 1.0 - self.data
        unsqueezed_data = unsqueezed_data.unsqueeze(0)
        output = self.model(unsqueezed_data)
        print(output)
        max_index = output.argmax(dim=1).item() 
        print(f"预测结果: {max_index}")
        self.result_label.configure(text=f'预测结果：{max_index}')

if __name__ == '__main__':
    window = Window()
    window.mainloop()