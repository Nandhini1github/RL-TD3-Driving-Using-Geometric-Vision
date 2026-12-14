"""Extract the recorded camera panels and render synchronized, standalone Matplotlib plots."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


class Clip:
    def __init__(self, folder, name, size, fps, stride, preview_width):
        self.path = folder / name
        self.stride = stride
        self.period_ms = round(1000 * stride / fps)
        self.preview_size = (preview_width, round(preview_width * size[1] / size[0]))
        self.preview = []
        self.command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "19",
                        "-preset", "fast", "-threads", "2", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(self.path.with_suffix(".mp4"))]

    def __enter__(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE)
        return self

    def write(self, rgb, i):
        self.proc.stdin.write(rgb.tobytes())
        if i % self.stride == 0:
            self.preview.append(Image.fromarray(cv2.resize(rgb, self.preview_size, interpolation=cv2.INTER_AREA)))

    def __exit__(self, exc_type, exc, tb):
        self.proc.stdin.close()
        code = self.proc.wait()
        if exc_type is None:
            if code:
                raise RuntimeError(f"Encoding {self.path} failed ({code})")
            self.preview[0].save(self.path.with_suffix(".gif"), save_all=True,
                                 append_images=self.preview[1:], loop=0, duration=self.period_ms)


class Plot:
    def __init__(self, rows, is_stop, split):
        self.fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), dpi=120, facecolor="white")
        self.fig.subplots_adjust(left=.062, right=.984, top=.83, bottom=.22, wspace=.25)
        self.time = np.arange(len(rows)) * .1
        self.series = []
        specs = [("speed_mps", "Camera-estimated speed", "Speed (m/s)", "tab:blue"),
                 ("range_est_m", "Stereo range to parked car", "Distance (m)", "tab:orange")
                 if is_stop else ("steer", "Applied steering", "Normalized command", "tab:orange")]
        for ax, (field, title, unit, color) in zip(axes, specs):
            y = rows[field].to_numpy(float)
            ax.set(title=title, xlabel="Simulation time (s)", ylabel=unit, xlim=(0, len(rows)*.1))
            if field == "steer":
                limit = max(.1, np.ceil(np.nanmax(np.abs(y))*10)/10)
                ax.set_ylim(-limit, limit)
                ax.axhline(0, color=".65", linewidth=.7)
            else:
                ax.set_ylim(0, max(1, np.ceil(np.nanmax(y)*1.05)))
            ax.grid(axis="y", color=".88", linewidth=.8)
            ax.spines[["top","right"]].set_visible(False)
            if split:
                ax.axvline(split*.1, color=".55", linestyle="--", linewidth=1)
                for x, label in ((.25,"Left bend"),(.75,"Right bend")):
                    ax.text(x,.96,label,transform=ax.transAxes,ha="center",va="top",color=".35",fontsize=9)
            # Two independent passes get separate lines, so the plot never connects their endpoints.
            for start,end in ((0,split),(split,len(y))) if split else ((0,len(y)),):
                line, = ax.plot([],[],color=color,lw=2)
                self.series.append((line,start,end,y))
            if is_stop and field == "speed_mps":
                override, = ax.plot([],[],"o",ms=3,color="tab:red",label="Brake override")
                self.series.append((override,0,len(y),np.where(rows.override.to_numpy(bool),y,np.nan)))
                ax.legend(loc="upper right",frameon=False,fontsize=9)
        self.fig.canvas.draw()
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def frame(self,i):
        canvas = self.fig.canvas
        canvas.restore_region(self.background)
        for line,start,end,y in self.series:
            stop = min(i+1,end)
            line.set_data(self.time[start:stop],y[start:stop])
            line.axes.draw_artist(line)
        return np.asarray(canvas.buffer_rgba())[:,:,:3]


def export(root, is_stop):
    folder = root / "media"
    paths = [root/"frames.csv"] if is_stop else [root/t/"frames.csv" for t in ("left","right")]
    tables = [pd.read_csv(p) for p in paths]
    for t in tables:
        if not np.array_equal(t.step, np.arange(len(t))) or not np.all(np.diff(t.frame)==1):
            raise ValueError("Telemetry frames must be consecutive and ordered")
    rows = pd.concat(tables,ignore_index=True)
    source = folder / ("carla-stereo-stop.mp4" if is_stop else "td3-bend-dashboard.mp4")
    cap = cv2.VideoCapture(str(source))
    # The original stop film contains two copies per step plus eight extra on each endpoint.
    repeat = np.full(len(rows),2 if is_stop else 1)
    if is_stop:
        repeat[[0,-1]] += 8
    try:
        if (cap.get(3),cap.get(4),cap.get(7)) != (1920,1080,int(repeat.sum())):
            raise ValueError(f"Unexpected source dimensions or frame count: {source}")
        fps, stride = (5,3) if is_stop else (10,5)
        plot = Plot(rows,is_stop,None if is_stop else len(tables[0]))
        with ExitStack() as stack:
            stack.callback(plt.close,plot.fig)
            clips = [stack.enter_context(Clip(folder,name,(960,540),fps,stride,384))
                     for name in ("front-camera","stereo-depth")]
            charts = stack.enter_context(Clip(folder,"telemetry",plot.fig.canvas.get_width_height(),fps,stride,768))
            for i,n in enumerate(repeat):
                ok, frame = cap.read()
                if not ok:
                    raise EOFError(f"Missing camera frame at step {i}")
                for panel,clip in enumerate(clips):
                    crop = frame[139:679,960*panel:960*(panel+1)]
                    clip.write(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),i)
                charts.write(plot.frame(i),i)
                for _ in range(n-1):
                    if not cap.grab():
                        raise EOFError(f"Missing repeated frame at step {i}")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=("stop","bends"))
    parser.add_argument("--run-dir",type=Path)
    args = parser.parse_args()
    is_stop = args.scene == "stop"
    export(args.run_dir or Path("results")/("carla_td3" if is_stop else "bend_stereo"),is_stop)
