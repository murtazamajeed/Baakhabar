# Sound system limitations

- Unknown-sound detection catches only part of the unfamiliar sounds; the
  rest are still mapped to the closest category.
- Single-label: with overlapping sounds the dominant one is reported.
- The live detector has a simple silence gate (RMS < 0.003) and averages
  the last 2 windows; it has not been evaluated on real-room recordings.
- CPU inference: about 0.25-0.5 s per 5 s of audio.

- Weak sounds reported in real use: single-rotor helicopter, washing machine,
  and rain confused with train.
- Extra sounds often missed: piano, drums, screaming and singing.
- The accuracy of the extra sounds has not been fully measured.
- Accuracy through a real microphone: Not yet measured.
- The wind filter has not been evaluated on recordings with real wind.
- If microphone data stops arriving, the app gives no warning.
- An alert's beep runs before its full-screen flash and briefly blocks the
  window.
- Not tested by the developer assistant: Windows, a real microphone, and the
  Tkinter app's unknown-sound display.
