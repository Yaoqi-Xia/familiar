# Familiar core technical direction

The user confirmed these six decisions on 2026-12-26. Use them to interpret the [project log](../README.md#project-log), earlier proposals, and experimental baselines. Discuss proposed changes with the user before revising the direction.

## Six decisions

1. **Train entirely in simulation and evaluate Sim-to-Real transfer.** Train Familiar on synthetic observations and trajectories. Freeze the model before evaluating it on real camera footage. Simulation can supply ground truth for supervision, including camera pose, depth, and contact labels.
2. **Use first-person monocular RGB as the sole external sensor input.** A single camera observes the scene from the user's viewpoint. The camera and pet can move independently. The pet's memory, previous actions, and goals are internal information. Simulator ground truth stays out of the deployed inputs.
3. **Represent the pet with a recurrent Agent Token (Option C).** Encode the scene as visual features and the pet's own state as a separate token. Carry that token across frames and update it from prior state, executed actions, and new visual evidence. The camera observes the physical scene before Godot draws the pet.
4. **Combine JEPA-style predictive learning with INTACT-style intent-to-action learning.** Train the model to predict future latent representations. Train a shared action predictor to connect both observed local changes and desired goal changes to actions. Evaluate the contribution of each objective against simpler baselines.
5. **Aim to remove runtime dependence on traditional SLAM and dense depth estimation.** This is an open research goal. Test whether the pet stays anchored to the same physical spot as the camera moves and recovers after occlusion. Existing tracking, SLAM, and depth experiments provide comparisons.
6. **Use Godot for final rendering and animation.** The model must expose enough information for Godot to place and animate the pet. The coordinate system, placement outputs, and interface between the model and Godot remain open.

## Model and user views

Design preference recorded on 2026-12-27. Keep the model's view independent of the appearance Godot shows the user. Both views refer to the same pet state and desk contact point. The model could use a simple sphere, an internal mask or the Agent Token alone. The representation remains open. In 007-D the tracker sees the desk RGB and an initial click, with no rendered pet in the RGB.

A proposed check replays identical observations, initial state and actions twice. Changing only the displayed character should leave the model inputs and predicted contact points unchanged. Check the alignment of each character's feet separately. A proxy drawn from the model's estimate carries that estimate forward and cannot independently verify its accuracy.

## What remains open

The simulator, network architecture, training schedule, evaluation thresholds, and deployment hardware still require separate decisions. A prototype may isolate one capability, such as spatial memory, before adding prediction or policy learning. Record which parts it actually tests.

For a pure simulation result, document the source of any pretrained weights. Real-image pretraining or fine-tuning belongs in a separate comparison. Distinguish results measured in simulation from transfer measured on a real camera.
