---
name: robot-operation
description: How to drive, look, reach and grasp reliably with the robot tools. Load this before the first robot action of any task.
---

# Operating the robot

1. **Look before you move.** Call `look` first. Sweep the camera yaw to find the target before you move. The drone's camera only
   tilts: turn the drone itself to look around.
2. **Measure, do not guess.** Call `measure_point` on the target and use the returned metres. Measure again after every `move`
   or `fly`, because the result is relative to the robot.
3. **Move in short legs.** There is no obstacle avoidance. Check the path in the image, and go around obstacles in two legs, with
   `move` on the ground or `fly` in the air.
4. **Zoom to read.** Use `zoom` 3 to 5 for labels, plates and gauges. Move closer if the text is still unclear.
5. **Pick up:** stop about half a metre from the object, `measure_point` on its middle, `reach` there, then `grasp`. Check
   `holding` in the result. If it is false, measure again and retry.
6. **Put down:** `reach` to a point slightly above the surface, then `release`. Look at the object to confirm where it landed.
7. **Check, then finish.** Confirm the result in an image before you call `finish`, and pass the answer if the task asks for one.
