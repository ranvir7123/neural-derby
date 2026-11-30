# Drishti: demo script (about 5 minutes)

Drishti is a vision assistant for blind and low-vision people. It runs fully on the laptop: no internet, nothing uploaded.
It uses the two course ideas the brief asks for:
- **Detection** (EfficientDet-Lite0): names objects, says where they are and how far away.
- **Segmentation** (DeepLab v3): labels every pixel. It powers the walking-path warning and the AI view.

On top of these, a low-light step brightens dark frames before the models see them. This links to ma'am's research on low-light scenes and on CAMEYE, her app for visually challenged people.

## Before you start
1. Start the server: in the `drishti/web` folder, run `python -m http.server 8766`.
2. Open Chrome at http://localhost:8766. Use Chrome, not the Claude app's browser, because the camera only works in Chrome.
3. Wait for all four rows on the yellow card to show a tick (three models and "Recorded voice, 146 phrases"), then press **Start camera and voice**. Allow the camera.
4. Turn the laptop volume up. Put a bottle, a cup and a chair within view of the camera.
5. Walking mode starts **off**, so the person sitting at the laptop does not set off "Stop, a person is in your path". Turn it on only for its moment in the script.

## The script
| Who | Do | Say |
|---|---|---|
| 1 | Point to the screen | "India has one of the largest numbers of blind and low-vision people in the world. Most phone apps that help them send the camera feed to the cloud, so they are slow, need internet and are not private. Drishti runs entirely on this laptop." |
| 1 | Point to the top bar | "All the models run on the laptop's graphics chip. The numbers along the bottom are measured live." |
| 2 | Stand back from the camera, then walk towards it | Let it speak: "Person, straight ahead, about 2 metres", then "Person approaching, 1 metre". Then say: "Detection gives the name. We turn the box size into a distance, and its position into a clock direction, the way blind people are taught to locate things." |
| 2 | Press **A** (AI view) | The picture is coloured by what each pixel is, with a key in the corner (Person, Chair, ...). Say: "This is segmentation: the second model gives every single pixel a label, not just a box." Press **A** again to turn it off. |
| 2 | Press **W** (Walking mode), then step into the yellow shape at the bottom of the picture | It says "Walking mode on". When you step into the shape, it plays a warning tone and says "Stop. A person is in your path." Step aside and it says "Path clear." Say: "When you are walking, we check the floor just ahead using the pixel labels." Press **W** again to turn it off. |
| 3 | Press **F** (or click Find an object, then bottle) | "Find mode. Looking for a bottle." Move the bottle around. The beeps come from the side the bottle is on and speed up as it gets centred. It says "Bottle straight ahead, within reach." Press **E** to go back. |
| 3 | Press **D** (dark room) | "Low vision often comes with low light." Point to the Low light column: brightness drops, the boost turns on, and the object count goes from raw to boosted. "Without the boost the detector misses objects; with it, it finds them." Press **D** again. |
| 4 | Press **M** (8-bit model) | Point to the Detection column: the model size drops from 13.8 MB to 4.6 MB and the milliseconds change. Say: "This is quantisation: the same detector stored as 8-bit numbers is a third of the size. On this laptop's graphics chip it is actually slower, because the chip works in decimals and has to unpack the 8-bit numbers. On a phone processor, 8-bit is the faster one. That is the trade-off edge AI is about." Press **M** again. |
| 4 | Turn Wi-Fi off (click the Wi-Fi icon in the taskbar) | The top bar changes to "Offline, still working" and it says "Internet is off. I am still working." Keep pointing the camera around so it keeps naming things. Turn Wi-Fi back on after. |
| 4 | Press **Space** | It describes the whole scene in one go. Close with: "Detection plus segmentation, running on the device, made useful for someone who cannot see the screen." |

## Keys
E explore · F find (press again to change the object) · W walking mode · A AI view · B low-light boost · D dark room · M 8-bit model · V voice on or off · Space describe the scene

## If something goes wrong
- **No sound:** check the volume, and that Voice (V) is on. Most sentences play from recorded phrase files in `drishti/web/audio` (recorded once with ElevenLabs, played offline). The scene description (Space) and anything not recorded use Windows' built-in voice, which also works offline.
- **"Recorded voice: Not found" on the start card:** the `audio` folder is missing. The app still talks, in the built-in voice.
- **Camera blocked:** click the camera icon in Chrome's address bar, allow it, and press Start again.
- **It keeps saying "Stop, a person is in your path":** Walking mode is on. Press **W** to turn it off.
- **Slow:** close other tabs. You can make the models run less often by adding `?det_ms=250&seg_ms=400` to the address.
- **No camera at all:** open http://localhost:8766/?src=test/walk.mp4 to run it on the test video. The `test` folder is not in git, so copy `walk.mp4` into `drishti/web/test/` first.

## Honest limits (say these if asked)
- Distances are estimates. They come from the typical size of each kind of object, so they are off when an object is unusually big or small.
- The path check and the AI view know 20 kinds of thing (people, chairs, tables, sofas, plants, bikes, cars, animals and a few more). They do not know walls, steps or holes yet; a depth model would be the next step.
- The AI view is updated about 4 times a second, so on something moving fast the colours trail slightly behind.
- The dark-room mode is simulated so the demo works in a bright classroom. It is labelled on screen.
