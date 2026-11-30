# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: blind and low-vision people who need to know what is around them (objects, where they are, how far away, whether the path ahead is clear). They use it by ear and keyboard, not by looking at the screen.
Today's audience for the screen itself: the UCS668 Edge AI professor and class, watching a 5-minute live demo on a laptop, run by 4 presenters.

## Product Purpose
Drishti is an on-device vision assistant. The camera feed goes through object detection (EfficientDet-Lite0) and scene segmentation (DeepLab v3), with a low-light boost before both, and the results are spoken aloud. Success in the demo: the class sees detection and segmentation working live, hears useful speech, and believes it runs entirely on the laptop.

## Positioning
Everything runs on the device: no internet, nothing uploaded. Most assistive camera apps send frames to the cloud; Drishti does not. It ties to the professor's research on low-light scenes and CAMEYE, her app for visually challenged people.

## Operating Context
A laptop in a bright classroom, projected or viewed from a few metres away. Presenters drive it from the keyboard (Space, E, F, W, A, B, D, M, V). Chrome, served from localhost. A test video can stand in for the camera.

## Capabilities and Constraints
Explore mode, Find mode (8 objects), Walking mode (path warning from segmentation), AI view (every pixel coloured by class), low-light boost and a simulated dark room, an 8-bit model switch, an offline badge, scene description on Space. Live measurements: milliseconds per model run, object counts, model size, scene brightness. Voice: pre-recorded clips made once with ElevenLabs and played offline, with the built-in voice as fallback.

## Brand Commitments
Name: Drishti (Hindi for "sight"). Atkinson Hyperlegible typeface (made for low-vision readers). Dark graphite ground with tactile-paving yellow, the yellow of the raised floor tiles that guide blind people at stations. Calm, professional, college-level; not flashy.

## Evidence on Hand
Measured on this laptop: detector about 24-29 ms on the graphics chip, segmenter about 14-20 ms. Model sizes 13.8 MB (32-bit) and 4.6 MB (8-bit). No user testing with blind people has been done; do not claim any.

## Product Principles
1. Speech first: the screen explains to sighted viewers what the user hears.
2. Show the proof live: every number on screen is measured, never decorative.
3. Nothing leaves the device.
4. Calm under pressure: warnings are clear, everything else is quiet.

## Accessibility & Inclusion
Large, high-contrast, legible type; every control reachable by one key; visible focus; respects reduced motion.
