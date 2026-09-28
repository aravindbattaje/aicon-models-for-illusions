# Generate visual illusions

This folder contains all the scripts that generate the different variants of illusions for silencing by motion.

## Usage

Execute the scripts within this folder to get an interactive window with the illusion -- each script is a different variant, that may also be parameterized in individual ways. Use the `-h` flag to get help on the parameters.

Example:

```
$ uv run python luminance/donut/random_init_placement/pure_rotation.py -h
usage: pure_rotation.py [-h] --rotate-speed INT --flicker-freq FLOAT [--dot-size FLOAT]
                        [--canvas-size INT] [--donut-inner-dia FLOAT]
                        [--donut-outer-dia FLOAT] [--num-dots INT]
                        [--only-record | --no-only-record] [--num-frames-to-record INT]
                        [--record-output-dir PATH]

Generates 'Luminance | Donut | Random Initial Placement | Pure Rotation' stimulus.

╭─ arguments ────────────────────────────────────────────────────────────────────────────╮
│ -h, --help              show this help message and exit                                │
│ --rotate-speed INT      The speed at which the donut rotates, in the rotation phase    │
│                         (deg/s). (required)                                            │
│ --flicker-freq FLOAT    Each dot's luminance sin-flicker frequency (Hz). (required)    │
│ --dot-size FLOAT        The size of the dots, as a fraction of the canvas size.        │
│                         (default: 0.016666666666666666)                                │
│ --canvas-size INT       The size of the SQUARE canvas in pixels. (default: 400)        │
│ --donut-inner-dia FLOAT                                                                │
│                         The inner diameter of the donut in the range [0, 1]. (default: │
│                         0.5)                                                           │
│ --donut-outer-dia FLOAT                                                                │
│                         The outer diameter of the donut in the range [0, 1]. (default: │
│                         0.8)                                                           │
│ --num-dots INT          The number of dots in the donut. (default: 50)                 │
│ --only-record, --no-only-record                                                        │
│                         If True, record the frames without user interaction, and exit  │
│                         right after recording. (default: False)                        │
│ --num-frames-to-record INT                                                             │
│                         If recording is requested ('s' key), half of                   │
│                         num_frames_to_record will be recorded with static donut, and   │
│                         the other half with moving donut. (default: 300)               │
│ --record-output-dir PATH                                                               │
│                         The directory where the output will be saved (relative or      │
│                         absolute). (default:                                           │
│                         output/luminance_donut_random_init_placement_pure_rotation)    │
╰────────────────────────────────────────────────────────────────────────────────────────╯
```

On pressing the `s` key, those scripts will also generate outputs to respective folders within `output`. 

To use these outputs as input stimuli for the model, you could either
- Copy-paste the required illusion variant to the `input_stimuli` folder in the parent directory.
- Use it an automated manner in scripts that import the "sketches" and run experiments as needed. (Hint: use only-record flag!)

## Graphics generation dependency

This depends on [py5](https://py5coding.org/index.html) (>=0.10.7a0), which is installed along with all the other dependencies by `uv sync` (see the [README in the parent folder](../README.md)). An important dependency for py5 is a Java runtime (JRE 17+, 21+ preferred), which is NOT installed by `uv sync`.

If you don't have Java installed already, you can install a local copy with the convenience script [install-jdk](https://github.com/jyksnw/install-jdk) (included as a project dependency):

```bash
uv run python -c "import jdk; print('Java installed to', jdk.install('21'))"
```
This provides output similar to following: `Java installed to /home/$USER/.jdk/jdk-21.0.x+y`

### Linux notes

py5 needs a display, even when only recording frames (e.g., with `--only-record` or via the `run_experiments_XXX.py` scripts). On a headless machine (server, container), use a virtual display such as Xvfb, e.g., `xvfb-run -a uv run python ...`. See also `misc/commands_convenience.txt` in the parent folder.

### macOS notes

py5 versions prior to 0.10.7a0 had significant issues on macOS (Java AWT threading crashes, window focus problems). These have been resolved in newer versions. If you encounter issues, ensure you are using py5 >=0.10.7a0 with JDK 21+.

## Creating animations of the illusions from saved image files

Below are some FFMPEG commands to create animations from the saved image files.

### GIF
```bash
ffmpeg -r 60 -f image2 -i img_%04d.png -filter_complex "[0:v] scale=300:-1,split [a][b];[a] palettegen [p];[b][p] paletteuse" silencing_by_motion.gif
```
Explanation: Input frames are read at 60 fps, and then scaled to 300 pixels width. The filter complex also generates the correct palette for the GIF, instead of using the default palette, which doesn't look that good for these images especially.

### MP4
```bash
ffmpeg -r 60 -f image2 -i img_%04d.png -c:v libx264 -crf 21 -preset slow -pix_fmt yuv420p silencing_by_motion.mp4
```
Explanation: Input frames are read at 60 fps, and then encoded to H.264 codec with a constant rate factor of 21 (lower, the better), and a slow encoding preset. The pixel format is set to yuv420p, which is supported by most "dumb" players.