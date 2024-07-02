# Author: Aravind Battaje

# TODO TODO TODO
# As of Mar 21, 2024, this code was simply moved from the old location to the new location.
# Proper refactoring is needed to make this code work with the new structure!!!
# Not doing now because this variant will not be used in the experiments.

from py5 import Sketch
from py5 import Py5KeyEvent
import numpy as np

from dataclasses import dataclass
import tyro

import json

@dataclass(frozen=True)
class DonutLuminanceNormalDistConfig:
    """Configuration for parameterizing the 'random' variant of this illusion.
    
    'Random' refers to the random placement of dots (without overlap) in a donut form. And the 
    speed of the donut is also randomly sampled from a normal distribution.
    """

    move_speed_mean : int
    """Mean rotation speed of each dot on donut (deg/s)."""

    move_speed_std : float
    """Standard deviation of rotation speed of each dot on donut (deg/s).
    0 would mean no variation in rotation speed."""

    flicker_freq : float
    """The frequency at which the dots flicker (Hz)."""

    dot_size : float = 1/60
    """The size of the dots, as a fraction of the canvas size."""

    canvas_size: int = 400
    """The size of the SQUARE canvas in pixels."""

    donut_inner_dia: float = 0.5
    """The inner diameter of the donut in the range [0, 1]."""

    donut_outer_dia: float = 0.8
    """The outer diameter of the donut in the range [0, 1]."""

    num_dots : int = 50
    """The number of dots in the donut."""

    num_frames_to_record : int = 300
    """If recording is requested ('s' key), 
    half of num_frames_to_record
    will be recorded with static donut, 
    and the other half with moving donut."""

    def __post_init__(self):
        assert self.num_dots > 0, "num_dots must be positive."
        assert self.donut_inner_dia >= 0 and self.donut_inner_dia <= 1, "donut_inner_dia must be in the range [0, 1]."
        assert self.donut_outer_dia >= 0 and self.donut_outer_dia <= 1, "donut_outer_dia must be in the range [0, 1]."
        assert self.donut_inner_dia < self.donut_outer_dia, "donut_inner_dia must be less than donut_outer_dia."
        assert self.move_speed_std >= 0, "move_speed_std must be non-negative."

class DonutLuminanceNormalDistSketch(Sketch):
    def __init__(self, config_args: DonutLuminanceNormalDistConfig):
        super().__init__()
        self.config_args = config_args

        self.should_record = False
        self.is_recording = False
        self.record_frame_counter = 0

    def settings(self):
        self.size(
            self.config_args.canvas_size,
            self.config_args.canvas_size)
        
    class DotOnDonut:
        def __init__(self, 
                     spawn_radius: float, spawn_angle: float, 
                     spawn_size: float,
                     flicker_freq: float,
                     move_speed_radians: float):
            self.x = spawn_radius * np.cos(spawn_angle)
            self.y = spawn_radius * np.sin(spawn_angle)
            self.r = spawn_size

            self.move_speed_radians = move_speed_radians
            self.accumulated_rotation = 0

            self.flicker_freq = flicker_freq

            self.luminance_start_phase = np.random.uniform(0, 2*np.pi)
        
        def draw(self,
                 sketch: Sketch,
                 rotate_amount_scale: float # [0, inf]
                 ):
            
            self.accumulated_rotation += self.move_speed_radians * rotate_amount_scale
            self.accumulated_rotation %= 2 * np.pi

            sketch.push()

            sketch.translate(sketch.width / 2, sketch.height / 2)
            sketch.rotate(self.accumulated_rotation)

            curr_luminance = (np.sin(
                sketch.millis() / 1000 * 2 * np.pi * self.flicker_freq 
                + self.luminance_start_phase) + 1) / 2 # [0, 1]
            sketch.fill(curr_luminance * 255)
            sketch.no_stroke()

            dot_width = self.r * 2
            sketch.ellipse(self.x, self.y, dot_width, dot_width)

            effective_dot_loc = (sketch.get_matrix() 
                                        @ np.array([self.x, self.y, 1]))

            sketch.pop()

            return effective_dot_loc.tolist(), curr_luminance, dot_width

    def setup(self):
        inner_allowed_radius = self.config_args.donut_inner_dia * self.width / 2
        outer_allowed_radius = self.config_args.donut_outer_dia * self.width / 2

        self.dots = []

        for dot_i in range(self.config_args.num_dots):
            # Add dots until one is found that doesn't overlap with any existing dot.
            num_resample = 0
            while True:
                if num_resample == 1000:
                    print(f'WARNING: For {dot_i}, could not find a non-overlapping dot after 1000 attempts.')
                elif num_resample > 10000:
                    raise RuntimeError(f'ERROR: For {dot_i}, could not find a non-overlapping dot after 10000 attempts.'
                                       'Consider reducing the number of dots, reducing dot size, or increasing donut size.')
                
                spawn_radius = np.random.uniform(inner_allowed_radius, outer_allowed_radius)
                spawn_angle = np.random.uniform(0, 2*np.pi)
                spawn_size = self.config_args.dot_size * self.width
                flicker_freq = self.config_args.flicker_freq

                if self.config_args.move_speed_std == 0:
                    move_speed_radians = np.deg2rad(self.config_args.move_speed_mean)
                else:
                    move_speed_radians = np.deg2rad(np.random.normal(
                        self.config_args.move_speed_mean, self.config_args.move_speed_std))

                new_dot = self.DotOnDonut(
                    spawn_radius, spawn_angle, spawn_size, flicker_freq, move_speed_radians)

                # Check if new dot overlaps with any existing dot.
                is_overlapping = False
                for existing_dot in self.dots:
                    if np.linalg.norm(np.array([new_dot.x, new_dot.y]) - 
                                      np.array([existing_dot.x, existing_dot.y])) < (
                                          new_dot.r + existing_dot.r):
                        is_overlapping = True
                        num_resample += 1
                        break

                if not is_overlapping:
                    self.dots.append(new_dot)
                    break

    def get_time_diff_seconds(self):
        if self.is_recording:
            # NOTE: this is a hack to make sure that the recording
            # is at the correct frame rate without jumps.
            return 1/60 # Expected frame rate
        else:
            # This is an approximated, smoothed time difference.
            return 1/self.get_frame_rate()
    
    def should_move(self):
        if self.is_recording:
            if self.record_frame_counter < self.config_args.num_frames_to_record / 2:
                return False
            else:
                return True
        else:
            return self.is_mouse_pressed
    
    def draw(self):
        self.background(128)

        if self.should_move():
            # Total move amount is scaled by the time difference.
            # So, if frame rate is 30 fps, amount to move is scaled
            # accordingly.
            move_amount_scale = self.get_time_diff_seconds()
        else:
            move_amount_scale = 0

        dots_on_donut_data = []
        for dot_ix, dot in enumerate(self.dots):
            drawn_dot_loc, drawn_dot_lum, drawn_dot_size = dot.draw(
                self, move_amount_scale)
            
            # Would be needed if recording was requested.
            if self.should_record:
                dots_on_donut_data.append({
                    "ix": dot_ix,
                    "lum": drawn_dot_lum,
                    "loc": drawn_dot_loc,
                    "size": drawn_dot_size,})

        self.draw_fixation_point()

        # Save frames to disk if requested.
        if self.should_record:
            if self.record_frame_counter >= self.config_args.num_frames_to_record:
                self.should_record = False
                self.is_recording = False
                self.record_frame_counter = 0
                print(f"Recording {self.config_args.num_frames_to_record} frames complete.")

                # Also dump the configuration to disk.
                with open(f"output/donut_luminance_random_normdist/config_args.json", "w") as f:
                    json.dump(self.config_args.__dict__, f)
                
                return
            else:
                self.save(
                    f"output/donut_luminance_random_normdist/img_{self.record_frame_counter:04d}.png",
                    use_thread=True)
                with open(f"output/donut_luminance_random_normdist/img_{self.record_frame_counter:04d}.json", "w") as f:
                    json.dump(dots_on_donut_data, f)

            self.is_recording = True
            self.record_frame_counter += 1

    def draw_fixation_point(self):
        self.fill(0)
        self.no_stroke()
        self.ellipse(
            self.width / 2, self.height / 2, 
            self.config_args.canvas_size / 100,
            self.config_args.canvas_size / 100)

    def key_typed(self, event: Py5KeyEvent):
        if event.get_key() == 's' and not self.is_recording:
            print("Starting recording...")
            print("NOTE: 's' will not be honored until recording is complete.")
            self.should_record = True


if __name__ == "__main__":
    config_args = tyro.cli(DonutLuminanceNormalDistConfig)

    donut_luminance_random_normdist_sketch = DonutLuminanceNormalDistSketch(config_args)
    donut_luminance_random_normdist_sketch.run_sketch()