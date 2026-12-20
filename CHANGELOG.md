# ZL Spectrum Equalizer

LICENSE and CODE are available at [https://github.com/ZL-Audio/ZLSpectrumEqualizer](https://github.com/ZL-Audio/ZLSpectrumEqualizer)

# Changelog

## Unreleased

### Sound and routing

- Update filter matching near Nyquist and the shape of higher-order peak filters. Existing sessions using these filters may sound different.
- Process Mid/Side bands before Left/Right bands, including in delta mode. This prevents recombination from adding signal back to a channel after a cut.
- On mono inputs, process all bands and the output in mono and disable stereo selection and splitting. Restore saved channel choices when the input returns to stereo.
- Default new dynamic targets to downward processing for gains near zero.

### Controls and display

- Add Flat and Soft control styles and Compact and Normal value displays. Flat and Compact are the defaults.
- Keep pass scaling and spectral dynamics settings when splitting or copying bands. Clear stale delta and solo states when reusing bands.
- Preserve automated slope and dynamics settings when switching between bands or refreshing the editor.
- Improve navigation between bands at the same frequency, note entry, mouse wheel control during drags, and output controls.

### Reliability and performance

- Handle audio blocks larger than the host's reported maximum and ignore invalid loudness readings during gain matching.
- Reset detector history when bands or input routing change. Preserve recent audio when resizing delays.
- Stream loudness measurements and reduce redundant filter calculations and editor redraws.

## 0.1.2

### Bug Fixes

- fix resetting `Control` and `Other` UI settings
- fix potential crashes when closing the plugin with the color picker open
- fix automatically keyboard focus grabbing
- fix incorrect display of slider values near zero

### New Features

- add a piano roll with note snapping and double-click band creation
- add optional frequency, gain, and note readouts
- add input/output peak meters
- add output channel selection: `Stereo`, `Left`, `Right`, `Mid`, and `Side`
- add a `Shift` shortcut to lock/unlock FFT freeze when freeze mode is enabled

### Improvements

- improve FFT performance and display stability
- improve automatic FFT freeze behavior

### Others

- raise the minimum supported macOS version to macOS 12

## 0.1.1

Bug fixes

- fix Linux combobox & text editor interaction issue

New Features

- add customized combobox alignment
- add customized FFT quality

Other Changes

- change the default FFT quality to `Normal` to prevent lags

## 0.1.0

BREAKING CHANGES

- fix incorrect fresh rate reported by internal refresh handler
    - you may notice the FFT analyzer decays in a different speed after the fix
    - you may need to re-adjust FFT `Speed` in UI settings

Bug fixes

- fix preset folder permission issue on macOS
- fix floating window position when dynamic is ON
- fix solo shortcuts regarding right-click

New Features

- add `Flat Gain` filter type
- add gain adjustment during solo
    - to fix the gain as zero, press `Ctrl/Command` during right-click dragging
- add FFT decibel scale maximum selection

Other Changes

- change filter close button to trash icon
- improve FFT analyzer precision

## 0.0.3

Bug fixes

- fix unresponsive Linux UI
- fix incorrect static gain compensation when stereo mode changes
- fix external side-chain button may not get updated display
- fix dynamic curve display beyond Nyquist
- fix potential race condition for FFT collision colour
- fix potential redundant value notification of sliders/buttons/comboboxes
- fix potential lagging caused by UI resizing

New Features

- add built-in preset manager (very early stage)

Other Changes

- adjust UI setting panel
  - remove import/export functions
  - add reveal folder button
- adjust combobox UI


## 0.0.2

BREAKING CHANGES

- fix the `Relative` dynamic mode
- use separate sensitivity controls for sliders/draggers

Bug fixes

- fix slider value editor display

New Features

- add dynamic delta (per band)

Improvements

- improve DSP performance (slightly)


## 0.0.1

- first version
