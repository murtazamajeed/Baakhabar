# Camera privacy

- Pictures are processed on this computer, in memory only.
- The camera code has no function that saves or sends a picture. The only
  internet use is the one-time model download, which the user starts.
- Nothing from the camera goes to History, reports or logs. Error messages in
  the console contain text only.
- The camera starts only when the user presses Start camera. Stop, leaving the
  page or closing the app releases it and clears the last picture.
- There is no face recognition. The model can say "person", not who it is.

Checked by reading the code, and with a simulated camera: no camera entry
appeared in History. Network traffic was not recorded.
