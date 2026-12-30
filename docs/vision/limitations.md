# Camera limitations

- Tried once on a Windows laptop with its own camera: it runs, but no figures
  were measured there. Not tested: unplugging a real camera, and denied camera
  permission.
- In that try, with the original model, a key was called "scissors" and a wallet
  "mobile phone". The trained model has not been tried on the laptop yet.
- Birds: it knows chicken, duck, goose, swan, eagle, owl, parrot, sparrow and penguin,
  and mixes some of them up. Another bird can be given one of these names. How often
  has not been measured.
- Keys: 5 of 9 close-up test photos were right. A key far away or in a crowded
  picture is usually missed.
- A phone is sometimes called a wallet (5 of 42 test pictures).
- It knows 145 kinds of object, some of them badly: windows were right in 5 of 25
  test photos, doors in 8, trees in 10, stairs in 10. Others are missed,
  shown as "Unknown object", or given a wrong name.
- When one object is swapped for another in the same place, the old name stays for
  about 0.4 seconds.
- "Unknown object" only means a low score. How often it is right:
  Not yet measured.
- Small, dark, blurred or partly hidden objects are expected to be harder. This
  has not been measured.
- It uses the computer's default camera. There is no way to choose another.
- The percentage on a box is the model's score, not its accuracy.
- On Windows, ONNX Runtime can fail to load beside other packages. The app then
  shows a message, and sound keeps working.
