# Drishti: demo script (about 4 minutes)

Drishti is a vision assistant for blind and low-vision people. It runs fully on the laptop: no internet, nothing uploaded.
It uses the two course ideas the brief asks for:
- **Detection** (EfficientDet-Lite0): names objects, says where they are and how far away.
- **Segmentation** (DeepLab v3): labels every pixel to check whether the walking path ahead is blocked.

On top of these, a low-light step brightens dark frames before the models see them. This links to ma'am's research on low-light scenes and on CAMEYE, her app for visually challenged people.

## Before you start
1. Start the server: in the `drishti/web` folder, run `python -m http.server 8766`.
2. Open Chrome at http://localhost:8766. Use Chrome, not the Claude app's browser, because the camera only works in Chrome.
3. Wait for both models to show a tick, then press **Start camera and voice**. Allow the camera.
4. Turn the laptop volume up. Put a bottle, a cup and a chair within view of the camera.

## The script
| Who | Do | Say |
|---|---|---|
| 1 | Point to the screen | "India has one of the largest numbers of blind and low-vision people in the world. Most phone apps that help them send the camera feed to the cloud, so they are slow, need internet and are not private. Drishti runs entirely on this laptop." |
| 1 | Point to the top bar | "Both models run on the laptop's graphics chip. The numbers along the bottom are measured live." |
| 2 | Stand still, then walk towards the camera | Let it speak: "Person, straight ahead, about 2 metres", then "Person approaching, 1 metre". Then say: "Detection gives the name. We turn the box size into a distance, and its position into a clock direction, the way blind people are taught to locate things." |
| 2 | Stand in the yellow walking-path shape | It plays a warning tone and says "Stop. A person is in your path." Step aside and it says "Path clear." Then say: "This is segmentation. Every pixel is labelled, and we check the floor area just ahead." Point to the small map. |
| 3 | Press **F** (or click Find an object, then bottle) | "Find mode. Looking for a bottle." Move the bottle around. The beeps come from the side the bottle is on and speed up as it gets centred. It says "Bottle straight ahead, within reach." |
| 3 | Press **D** (simulate a dark room) | "Low vision often comes with low light." Point to the Low light column: brightness drops, the boost turns on, and the object count goes from raw to boosted. "Without the boost the detector misses objects; with it, it finds them." |
| 4 | Press **Space** | It describes the whole scene in one go. Close with: "Detection plus segmentation, running on the device, made useful for someone who cannot see the screen." |

## Keys
E explore · F find (press again to change the object) · B low-light boost · D simulate dark room · V voice on or off · Space describe the scene

## If something goes wrong
- **No sound:** check the volume, and that Voice (V) is on. The speech uses Windows' built-in voices, which work offline.
- **Camera blocked:** click the camera icon in Chrome's address bar, allow it, and press Start again.
- **Slow:** close other tabs. You can make the models run less often by adding `?det_ms=250&seg_ms=400` to the address.
- **No camera at all:** open http://localhost:8766/?src=test/walk.mp4 to run it on the test video. The `test` folder is not in git, so copy `walk.mp4` into `drishti/web/test/` first.

## Honest limits (say these if asked)
- Distances are estimates. They come from the typical size of each kind of object, so they are off when an object is unusually big or small.
- The path check knows 20 kinds of object (people, chairs, tables, sofas, plants, bikes, cars, animals). It does not know walls, steps or holes yet; a depth model would be the next step.
- The dark-room mode is simulated so the demo works in a bright classroom. It is labelled as simulated on screen.
