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

@dataclass(frozen=True)
class StimulusConfig:
    """Generates 'Luminance | Square | Random Initial Placement | Rotation + Walking' stimuli.
    
    Walking refers to the dots translating within the square confines. The meaning of 
    translation here is identical to the Q Wu et al. 2021.
    """

    rotate_speed : float
    """The rotation speed of the square about its center (deg/s)."""

    walking_speed : float
    """The speed at which the dots 'walk' within the square (proportion_of_width/s)."""

    flicker_freq : float
    """The frequency at which the dots flicker (Hz)."""

    dot_size : float = 1/60
    """The size of the dots, as a fraction of the canvas size."""

    canvas_size: int = 400
    """The size of the SQUARE canvas in pixels."""

    square_inner_width: float = 0.5
    """The inner width of the square in the range [0, 1]."""

    square_outer_width: float = 0.7
    """The outer width of the square in the range [0, 1]."""

    num_dots : int = 75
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
        assert self.square_inner_width >= 0 and self.square_inner_width <= 1, (
            "square_inner_width must be in the range [0, 1].")
        assert self.square_outer_width >= 0 and self.square_outer_width <= 1, (
            "square_outer_width must be in the range [0, 1].")
        assert self.square_inner_width < self.square_outer_width, (
            "donut_inner_dia must be less than donut_outer_dia.")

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

        self.accumulated_rotation = 0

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
        
    class DotOnSquare:
        def __init__(self, 
                     spawn_x: float, spawn_y: float, 
                     spawn_size: float,
                     flicker_freq: float):
            self.x = spawn_x
            self.y = spawn_y
            self.r = spawn_size

            self.flicker_freq = flicker_freq

            self.luminance_start_phase = np.random.uniform(0, 2*np.pi)
        
        def draw(self, sketch: Sketch,
                 walk_amount: float = 0,
                 rotation_amount: float = 0,
                 time_seconds: float = 0):
            sketch.push()

            sketch.translate(sketch.width / 2, sketch.height / 2)
            sketch.rotate(rotation_amount)

            # Walk the dot
            xy_np = np.array([self.x, self.y])
            larger_coordinate = np.argmax(np.abs(xy_np))
            smaller_coordinate = np.argmin(np.abs(xy_np))
            value_larger_coordinate = xy_np[larger_coordinate]
            sign_of_larger_coordinate = np.sign(value_larger_coordinate)

            ############################
            # NOTE: Flipping the walk sign here to align with the left-hand
            # system of the canvas (rotations).
            walk_amount = -walk_amount
            ############################
            sign_of_walk_amount = np.sign(walk_amount)

            if larger_coordinate == 1:
                xy_np[smaller_coordinate] = xy_np[smaller_coordinate] + sign_of_larger_coordinate * walk_amount
            else:
                xy_np[smaller_coordinate] = xy_np[smaller_coordinate] - sign_of_larger_coordinate * walk_amount

            # Account for the excess amount that
            excess_amount = np.abs(xy_np[smaller_coordinate]) - np.abs(value_larger_coordinate)
            if excess_amount > 0:
                xy_np[larger_coordinate] = xy_np[larger_coordinate] - sign_of_larger_coordinate * excess_amount
                if larger_coordinate == 1:
                    xy_np[smaller_coordinate] = sign_of_walk_amount * value_larger_coordinate
                else:
                    xy_np[smaller_coordinate] = sign_of_walk_amount * -value_larger_coordinate

            self.x, self.y = xy_np[0], xy_np[1]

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
        square_allowed_inner_halfwidth = self.config_args.square_inner_width * self.width / 2
        square_allowed_outer_halfwidth = self.config_args.square_outer_width * self.width / 2

        self.dots = []

        for dot_i in range(self.config_args.num_dots):
            # Add dots until one is found that doesn't overlap with any existing dot.
            num_resample = 0
            while True:
                if num_resample == 5000:
                    print(f'WARNING: For {dot_i}, could not find a non-overlapping dot after 5000 attempts.')
                elif num_resample > 50000:
                    raise RuntimeError(f'ERROR: For {dot_i}, could not find a non-overlapping dot after 50000 attempts.'
                                       'Consider reducing the number of dots, reducing dot size, or increasing donut size.')
                
                spawn_x = np.random.uniform(-square_allowed_outer_halfwidth,
                                            square_allowed_outer_halfwidth)
                spawn_y = np.random.uniform(-square_allowed_outer_halfwidth,
                                            square_allowed_outer_halfwidth)
                spawn_size = self.config_args.dot_size * self.width
                flicker_freq = self.config_args.flicker_freq

                new_dot = self.DotOnSquare(
                    spawn_x, spawn_y, spawn_size, flicker_freq)

                # Check if new dot overlaps with any existing dot 
                # or is within the inside allowed width.
                is_overlapping = False
                for existing_dot in self.dots:
                    if np.linalg.norm(np.array([new_dot.x, new_dot.y]) - 
                                      np.array([existing_dot.x, existing_dot.y])) < (
                                          new_dot.r + existing_dot.r):
                        is_overlapping = True
                        num_resample += 1
                        break

                is_inside_allowed_width = False
                if np.max(np.abs([new_dot.x, new_dot.y])) < square_allowed_inner_halfwidth: # L_inf norm
                    is_inside_allowed_width = True
                    num_resample += 1
                    continue

                if not is_overlapping and not is_inside_allowed_width:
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

        if self.should_move():
            walk_amount_pixels = (self.config_args.walking_speed 
                                         * self.width 
                                         * self.get_time_diff_seconds())
            rotate_amount_radians = (self.config_args.rotate_speed / 
                        360 * 2 * np.pi *
                        self.get_time_diff_seconds())
            self.accumulated_rotation += rotate_amount_radians
            self.accumulated_rotation %= 2 * np.pi
        else:
            walk_amount_pixels = 0
            # rotate_amount = 0

        dots_on_donut_data = []
        for dot_ix, dot in enumerate(self.dots):
            drawn_dot_loc, drawn_dot_lum, drawn_dot_size = dot.draw(
                self, 
                walk_amount=walk_amount_pixels,
                rotation_amount=self.accumulated_rotation,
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