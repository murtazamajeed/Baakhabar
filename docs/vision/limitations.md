# Camera limitations

- **Not tested:** Windows, a real camera, a camera unplugged for real, and
  Windows camera permission.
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
