# Camera limitations

- Tried once on a Windows laptop with its own camera: it runs, but no figures
  were measured there. Not tested: unplugging a real camera, and denied camera
  permission.
- Keys and wallets are not among its 80 objects. In that try it called a key
  "scissors" and a wallet "mobile phone".
- It knows 80 kinds of object. Others are missed, shown as "Unknown object", or
  given a wrong name. In one test photo it called part of the scene a
  toothbrush.
- "Unknown object" only means a low score. How often it is right:
  Not yet measured.
- Small, dark, blurred or partly hidden objects are expected to be harder. This
  has not been measured.
- It uses the computer's default camera. There is no way to choose another.
- The percentage on a box is the model's score, not its accuracy.
- On Windows, ONNX Runtime can fail to load beside other packages. The app then
  shows a message, and sound keeps working.
