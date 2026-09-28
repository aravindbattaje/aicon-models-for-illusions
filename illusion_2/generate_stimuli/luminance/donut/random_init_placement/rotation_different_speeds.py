# Author: Aravind Battaje

from py5 import Sketch
from py5 import Py5KeyEvent
import numpy as np

from dataclasses import dataclass
import tyro

import json
import pickle

import logging

from pathlib import Path

from typing import Tuple
import enum

@dataclass(frozen=True)
class StimulusConfig:
    """Generates 'Luminance | Donut | Random Initial Placement | Rotation Different Speeds' stimulus.
    """
    flicker_freq : float
    """Each dot's luminance sin-flicker frequency (Hz)."""

    rotate_speed_limits : Tuple[int, int] = (-100, 100)
    """The two ends of rotation speeds (deg/s) to be used in conjunction
    with the speed_selection parameter."""

    class SpeedSelection(enum.Enum):
        """The speed selection method."""
        EXTREMES = enum.auto()
        """Half of the dots will take the speed specified by rotate_speed_limits[0],
        and the other half will take the speed specified by rotate_speed_limits[1]."""
        RANDOM_UNIFORM = enum.auto()
        """Randomly select a speed from the given rotate_speed_limits."""
        RANDOM_NORMAL = enum.auto()
        """Randomly select a speed from a normal distribution with the given
        rotate_speed_limits as the mean and standard deviation."""

    speed_selection : SpeedSelection = SpeedSelection.EXTREMES
    """The speed selection method."""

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

    only_record : bool = False
    """If True, record the frames without user interaction,
    and exit right after recording."""

    num_frames_to_record : int = 300
    """If recording is requested ('s' key), 
    half of num_frames_to_record
    will be recorded with static donut, 
    and the other half with moving donut."""

    record_output_dir : Path = Path("output") / "_".join(
        Path(__file__).resolve().relative_to(
            next(p for p in Path(__file__).resolve().parents if p.name == "generate_stimuli")
        ).with_suffix("").parts)
    """The directory where the output will be saved (relative or absolute)."""

    def __post_init__(self):
        assert self.num_dots > 0, "num_dots must be positive."
        assert self.donut_inner_dia >= 0 and self.donut_inner_dia <= 1, "donut_inner_dia must be in the range [0, 1]."
        assert self.donut_outer_dia >= 0 and self.donut_outer_dia <= 1, "donut_outer_dia must be in the range [0, 1]."
        assert self.donut_inner_dia < self.donut_outer_dia, "donut_inner_dia must be less than donut_outer_dia."

class StimulusSketch(Sketch):
    def __init__(self, config_args: StimulusConfig, log_silent=False):
        super().__init__()
        self.config_args = config_args

        if not log_silent:
            logging.basicConfig(
                level=logging.INFO,
                format='[%(levelname)s] %(message)s'
                )
        else:
            # NOTE: below code should not log anything "critical"!
            logging.basicConfig(
                level=logging.CRITICAL,
                format='[%(levelname)s] %(message)s'
                )

        self.only_record = config_args.only_record
        if self.only_record:
            logging.warning("Only-record flag is set. Sketch will exit after recording!")

        # Default is false, but if only_record is true, then
        # should_record should happen from the very beginning!
        self.should_record = self.only_record 
        self.is_recording = self.only_record
        self.record_frame_counter = 0

    def settings(self):
        if self.config_args.only_record:
            # If only recording, do not show the window
            self.size(
                self.config_args.canvas_size,
                self.config_args.canvas_size,
                Sketch.HIDDEN)
        else:
            # If not only recording, use the default renderer
            # => show the window!
            self.size(
                self.config_args.canvas_size,
                self.config_args.canvas_size)
        
    class DotOnDonut:
        def __init__(self, 
                     spawn_radius: float, spawn_angle: float, 
                     spawn_size: float,
                     flicker_freq: float,
                     assigned_speed: float = 0):
            self.x = spawn_radius * np.cos(spawn_angle)
            self.y = spawn_radius * np.sin(spawn_angle)
            self.r = spawn_size

            self.flicker_freq = flicker_freq

            self.luminance_start_phase = np.random.uniform(0, 2*np.pi)

            self._assigned_speed = assigned_speed
            self._total_accumulated_rotation = 0

        def get_assigned_speed(self):
            return self._assigned_speed
        
        def get_total_accumulated_rotation(self):
            return self._total_accumulated_rotation
        
        def set_total_accumulated_rotation(self, new_rotation):
            self._total_accumulated_rotation = new_rotation
        
        def draw(self, sketch: Sketch,
                 rotation_amount: float = 0,
                 time_seconds: float = 0):
            sketch.push()

            sketch.translate(sketch.width / 2, sketch.height / 2)
            sketch.rotate(rotation_amount)

            curr_luminance = (np.sin(
                time_seconds * 2 * np.pi * self.flicker_freq 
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
                    logging.warning(f'For {dot_i}, could not find a non-overlapping dot after 1000 attempts.')
                elif num_resample > 10000:
                    raise RuntimeError(f'ERROR: For {dot_i}, could not find a non-overlapping dot after 10000 attempts.'
                                       'Consider reducing the number of dots, reducing dot size, or increasing donut size.')
                
                spawn_radius = np.random.uniform(inner_allowed_radius, outer_allowed_radius)
                spawn_angle = np.random.uniform(0, 2*np.pi)
                spawn_size = self.config_args.dot_size * self.width
                flicker_freq = self.config_args.flicker_freq

                if config_args.speed_selection == StimulusConfig.SpeedSelection.EXTREMES:
                    if dot_i < self.config_args.num_dots // 2:
                        assigned_speed = self.config_args.rotate_speed_limits[0]
                    else:
                        assigned_speed = self.config_args.rotate_speed_limits[1]
                elif config_args.speed_selection == StimulusConfig.SpeedSelection.RANDOM_UNIFORM:
                    assigned_speed = np.random.uniform(
                        self.config_args.rotate_speed_limits[0],
                        self.config_args.rotate_speed_limits[1])
                elif config_args.speed_selection == StimulusConfig.SpeedSelection.RANDOM_NORMAL:
                    raise NotImplementedError("Random normal speed selection not implemented yet.")
                else:
                    raise ValueError("Unknown speed selection method.")

                new_dot = self.DotOnDonut(
                    spawn_radius, spawn_angle, spawn_size, flicker_freq, assigned_speed)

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

    def get_seconds(self):
        if self.is_recording:
            # NOTE: this is a hack to make sure that the recording
            # is at the correct frame rate without jumps.
            return self.record_frame_counter / 60
        else:
            return self.millis() / 1000
    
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

        dots_on_donut_data = []
        for dot_ix, dot in enumerate(self.dots):
            # NOTE: not ideal to do it the following way, where
            # half of the class-related things are exposed outside.
            # But this is OK. It's a small and hacky sketch.
            
            assigned_speed = dot.get_assigned_speed()
            total_accumulated_rotation = dot.get_total_accumulated_rotation()

            if self.should_move():
                move_amount_radians = (assigned_speed / 
                            360 * 2 * np.pi *
                            self.get_time_diff_seconds())
                total_accumulated_rotation += move_amount_radians
                total_accumulated_rotation %= 2 * np.pi
                dot.set_total_accumulated_rotation(total_accumulated_rotation)

            drawn_dot_loc, drawn_dot_lum, drawn_dot_size = dot.draw(
                self,
                total_accumulated_rotation,
                time_seconds=self.get_seconds())
            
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
                logging.info(f"Recording {self.config_args.num_frames_to_record} frames complete.")
                logging.info(f"Output saved to {self.config_args.record_output_dir.absolute()}.")

                # Also dump the configuration to disk.
                # First binary dump, then human readable dump.
                with open(self.config_args.record_output_dir / "config_args.pkl", "wb") as f:
                    pickle.dump(self.config_args, f)
                with open(self.config_args.record_output_dir / "config_args.txt", "w") as f:
                    f.write(repr(self.config_args))
                
                return
            else:
                self.save(
                    self.config_args.record_output_dir / f"img_{self.record_frame_counter:04d}.png",
                    use_thread=True)
                with open(self.config_args.record_output_dir / f"img_{self.record_frame_counter:04d}.json", "w") as f:
                    json.dump(dots_on_donut_data, f)

            self.is_recording = True
            self.record_frame_counter += 1

        # Check if the user wants to ONLY record.
        # If so, and recording is done, then exit.
        if self.only_record:
            if not self.is_recording:
                self.exit_sketch()

    def draw_fixation_point(self):
        self.fill(0)
        self.no_stroke()
        self.ellipse(
            self.width / 2, self.height / 2, 
            self.config_args.canvas_size / 100,
            self.config_args.canvas_size / 100)

    def key_typed(self, event: Py5KeyEvent):
        if not self.only_record:
            if event.get_key() == 's' and not self.is_recording:
                logging.info("Starting recording of stimuli...")
                logging.info("NOTE: 's' will not be honored until recording is complete.")
                self.should_record = True


if __name__ == "__main__":
    config_args = tyro.cli(StimulusConfig)
    sketch = StimulusSketch(config_args)
    sketch.run_sketch()