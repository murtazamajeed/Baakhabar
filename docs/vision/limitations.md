# Camera limitations

- Tried once on a Windows laptop with its own camera: it runs, but no figures
  were measured there. Not tested: unplugging a real camera, and denied camera
  permission.
- In that try, with the original model, a key was called "scissors" and a wallet
  "mobile phone". The trained model has not been tried on the laptop yet.
- Keys: 6 of 9 close-up test photos were right. A key far away or in a crowded
  picture is usually missed.
- A phone is sometimes called a wallet (5 of 42 test pictures).
- It knows 83 kinds of object. Others are missed, shown as "Unknown object", or
  given a wrong name.
- "Unknown object" only means a low score. How often it is right:
  Not yet measured.
- Small, dark, blurred or partly hidden objects are expected to be harder. This
  has not been measured.
- It uses the computer's default camera. There is no way to choose another.
- The percentage on a box is the model's score, not its accuracy.
- On Windows, ONNX Runtime can fail to load beside other packages. The app then
  shows a message, and sound keeps working.
