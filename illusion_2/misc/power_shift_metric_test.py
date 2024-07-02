# Author: Aravind Battaje
import numpy as np
import matplotlib.pyplot as plt

# A big problem in the analyses so far (Apr 2024) is that "power shift" or some similar
# metric of comparison is riddled with a fundamental problem. Power shift is similar
# to "spectral ratio" where the amplitude of two signals are compared by simply
# dividing the amplitude at each frequency, and looking at the "shift" in amplitude/power.
# However, this suffers from the division issue! When the signal in denominator has 
# zero amplitude/power, the ratio is undefined! In practice, zero never occurs with FFT.
# But even for the pure sinusoidal signal, the lowest amplitude DEPENDS on the frequency
# of that signal. For example, signal 1 below or any of its integer multiples will have
# minimum amplitude in the range of 1e-30 to 1e-15, whereas signal 2 will have minimum
# amplitude in the range of 1e-5 to 1e-3
def demo_simple_approach_problem():
    # First create a signal
    SIGNAL_AMPLITUDE = 1.0
    SIGNAL_LENGTH = 5 # seconds
    SAMPLING_FREQ = 60.0 # Hz
    t = np.arange(0, SIGNAL_LENGTH, 1/SAMPLING_FREQ)

    SIGNAL_1_FREQ = 0.2 # Hz, could be 0.4, 0.6, 0.8, etc.
    SIGNAL_2_FREQ = 0.25 # Hz, could be 0.35, 0.45, 0.55, etc.

    signal_1 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_1_FREQ*t)
    signal_2 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_2_FREQ*t)

    # Now calculate the FFT
    fft_1 = np.fft.rfft(signal_1)
    fft_1_amp = np.abs(fft_1 / len(signal_1))**2
    fft_2 = np.fft.rfft(signal_2)
    fft_2_amp = np.abs(fft_2 / len(signal_2))**2

    # Print the minimum amplitude
    print(f"For {SIGNAL_1_FREQ} Hz, {np.min(fft_1_amp) = }")
    print(f"For {SIGNAL_2_FREQ} Hz, {np.min(fft_2_amp) = }")
print("Simple approach problem:")
demo_simple_approach_problem()

# So, the experiments so far used the simple approach of only evaluating at signals
# that don't align well with the multiples of frequency similar to signal 1 above.
# Using 0.25, 0.35, 0.45, etc. e.g., gives very similar results, of course
# provided the signal is of the same length (300 samples in this case).

# The better thing to do would be to account for this problem with FFT, by
# performing some sort of normalization, assuming some kind of "noise floor".
# This would mean, simply assuming that there would be a small amount of noise
# at all frequencies on both signals, and then normalizing the amplitude at each
# frequency by this noise floor. This would make the comparison more robust.
def demo_better_approach():
    # First create a signal
    SIGNAL_AMPLITUDE = 1.0
    SIGNAL_LENGTH = 5 # seconds
    SAMPLING_FREQ = 60.0 # Hz
    t = np.arange(0, SIGNAL_LENGTH, 1/SAMPLING_FREQ)

    SIGNAL_1_FREQ = 0.2 # Hz, could be 0.4, 0.6, 0.8, etc.
    SIGNAL_2_FREQ = 0.25 # Hz, could be 0.35, 0.45, 0.55, etc.

    signal_1 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_1_FREQ*t)
    signal_2 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_2_FREQ*t)

    # Now calculate the FFT
    fft_1 = np.fft.rfft(signal_1)
    fft_1_amp = np.abs(fft_1 / len(signal_1))
    fft_2 = np.fft.rfft(signal_2)
    fft_2_amp = np.abs(fft_2 / len(signal_2))

    # Now add some epsilon pretending "noise floor"
    epsilon = 5e-4 # 0.5 would be max amplitude; so 0.5/1000 = 5e-4
    fft_1_amp += epsilon
    fft_2_amp += epsilon
    fft_1_amp /= np.max(fft_1_amp)
    fft_2_amp /= np.max(fft_2_amp)

    # Print the minimum amplitude
    print(f"For {SIGNAL_1_FREQ} Hz, {np.min(fft_1_amp) = }")
    print(f"For {SIGNAL_2_FREQ} Hz, {np.min(fft_2_amp) = }")

    # Trying with power too (more true to its name -- power shift)
    fft_1_pow = np.abs(fft_1 / len(signal_1))**2
    fft_2_pow = np.abs(fft_2 / len(signal_2))**2
    
    # Add some epsilon pretending "noise floor"
    epsilon = 2.5e-4 # 0.25 would be max power; so 0.25/1000 = 2.5e-4
    fft_1_pow += epsilon
    fft_2_pow += epsilon
    fft_1_pow /= np.max(fft_1_pow)
    fft_2_pow /= np.max(fft_2_pow)

    # Print the minimum power
    print(f"For {SIGNAL_1_FREQ} Hz, {np.min(fft_1_pow) = }")
    print(f"For {SIGNAL_2_FREQ} Hz, {np.min(fft_2_pow) = }")
print("Better approach:")
demo_better_approach()

# Just to be sure, a little more structured analysis is done below.
def plot_better_approach():
    # First create a signal
    SIGNAL_AMPLITUDE = 1.0
    SIGNAL_LENGTH = 5 # seconds
    SAMPLING_FREQ = 60.0 # Hz
    t = np.arange(0, SIGNAL_LENGTH, 1/SAMPLING_FREQ)

    EPSILON = 2.5e-4

    # "Base" signal
    SIGNAL_1_FREQ = 0.2 # Hz
    signal_1 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_1_FREQ*t)
    fft_1 = np.fft.rfft(signal_1)
    fft_1_pow = np.abs(fft_1 / len(signal_1))**2
    fft_1_pow += EPSILON
    fft_1_pow /= np.max(fft_1_pow)
    signal_1_min_pow = np.min(fft_1_pow)

    # "Comparison" signal
    signal_2_freqs = np.arange(0.05, 2.5, 0.01)
    fft_2_pows = []
    for signal_2_freq in signal_2_freqs:
        signal_2 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*signal_2_freq*t)
        fft_2 = np.fft.rfft(signal_2)
        fft_2_pow = np.abs(fft_2 / len(signal_2))**2
        fft_2_pow += EPSILON
        fft_2_pow /= np.max(fft_2_pow)
        fft_2_pows.append(fft_2_pow)

    # Get the minimum power for each comparison signal
    signal_2_min_pows = np.min(fft_2_pows, axis=1)

    # Plot the results
    fig, ax = plt.subplots(2, 1)

    ax[0].plot(signal_2_freqs, signal_2_min_pows, label='Comparison Signal')
    ax[0].axhline(signal_1_min_pow, color='red', alpha=0.5, label='Base Signal')
    ax[0].set_xlabel('Frequency (Hz)')
    ax[0].set_ylabel('Minimum Power')
    ax[0].legend()

    ax[1].plot(signal_2_freqs, signal_2_min_pows / signal_1_min_pow, label='Comparison Signal')
    ax[1].axhline(1.0, color='red', alpha=0.5, label='Base Signal')
    ax[1].set_xlabel('Frequency (Hz)')
    ax[1].set_ylabel('Power Ratio')
    ax[1].legend()

    fig.suptitle(f'Power Shift Metric Test (Base Freq. = {SIGNAL_1_FREQ} Hz)')

    plt.tight_layout()
    plt.savefig('power_shift_metric_test.png')
    plt.close()
plot_better_approach()

# NOTE: the above hack should work fine by ignoring power shift below ~2.5
# as it can be attributed to noise in the worst case. However, this would
# still not do a good job for really low frequencies, e.g., signal freq <0.1 Hz.
# UPDATE NOTE May 2, 2024: actually, this is not true. The power shift of max. ~2.5
# applies EVERYWHERE, and it's not a threshold (facepalm). But it is verified now 
# FOR SURE that the model is not doing anything bad -- only analyses suffers
# from random scaling. Refer to `20240501_default_slightly_finer_range` experiment
# for more details on this!

# As a hacky solution to conducting experiments, it might make sense to identify
# particular frequency values that have similar scaling. Then experiments can be
# simply conducted at these frequencies, and the results will look like they
# have the same scale.
def plot_frequencies_with_similar_range():
    # First create a signal
    SIGNAL_AMPLITUDE = 1.0
    SIGNAL_LENGTH = 5 # seconds
    SAMPLING_FREQ = 60.0 # Hz
    t = np.arange(0, SIGNAL_LENGTH, 1/SAMPLING_FREQ)

    EPSILON = 2.5e-4

    # "Base" signal
    SIGNAL_1_FREQ = 0.2 # Hz
    signal_1 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*SIGNAL_1_FREQ*t)
    fft_1 = np.fft.rfft(signal_1)
    fft_1_pow = np.abs(fft_1 / len(signal_1))**2
    fft_1_pow += EPSILON
    fft_1_pow /= np.max(fft_1_pow)
    signal_1_min_pow = np.min(fft_1_pow)

    # "Comparison" signal
    signal_2_freqs = np.arange(0.05, 1.75, 0.001)
    fft_2_pows = []
    for signal_2_freq in signal_2_freqs:
        signal_2 = SIGNAL_AMPLITUDE * np.sin(2*np.pi*signal_2_freq*t)
        fft_2 = np.fft.rfft(signal_2)
        fft_2_pow = np.abs(fft_2 / len(signal_2))**2
        fft_2_pow += EPSILON
        fft_2_pow /= np.max(fft_2_pow)
        fft_2_pows.append(fft_2_pow)

    # Get the minimum power for each comparison signal
    signal_2_min_pows = np.min(fft_2_pows, axis=1)
    power_shifts = signal_2_min_pows / signal_1_min_pow

    DESIRED_SCALE = 1.25
    desired_scale_line = np.ones_like(signal_2_freqs) * DESIRED_SCALE

    # The points where this desired scale line meets the power_shifts
    idx = np.argwhere(np.diff(np.sign(power_shifts - desired_scale_line))).flatten()

    # Plot the results
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.plot(signal_2_freqs, power_shifts, label=f'Comparison Signal (Base Freq. = {SIGNAL_1_FREQ} Hz)')
    ax.plot(signal_2_freqs, desired_scale_line, 'r--', alpha=0.5, label='Desired Scale')
    ax.plot(signal_2_freqs[idx], power_shifts[idx], 'ro', label='Closest Point')
    # Annotate the closest point
    for i in idx:
        ax.annotate(f'{signal_2_freqs[i]:.2f}', (signal_2_freqs[i], power_shifts[i]))
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Power Shift')
    ax.legend()
    
    fig.suptitle('Points with Similar Power Shift Scale')

    plt.tight_layout()
    plt.savefig('power_shift_metric_test_frequencies.png')
    plt.close()
plot_frequencies_with_similar_range()