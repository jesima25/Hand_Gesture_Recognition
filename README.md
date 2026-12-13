# GestureDeck - Real-time Hand Gesture Recognition & Media Control

Detects the 21 hand landmarks in real time from a webcam, classifies hand gestures with
rule-based finger logic (no training needed) and maps them to media actions.

## Gestures
| Gesture       | Action (demo)   | Trigger                   |
|---------------|-----------------|---------------------------|
| Open palm     | Play / Pause    | hold 0.8 s                |
| Fist          | Mute / Unmute   | hold 0.8 s                |
| Thumb up      | Volume up       | hold, repeats while held  |
| Thumb down    | Volume down     | hold, repeats while held  |
| Peace         | Next track      | hold 0.8 s                |
| Point         | Previous track  | hold 0.8 s                |
| OK sign       | shown on screen | -                         |
| Three fingers | shown on screen | -                         |
| Four fingers  | shown on screen | -                         |

## Setup
    pip install -r requirements.txt
    python -c "import cv2; print('OK')"

Tested on Python 3.12. Models download automatically on first run into ./models.

## Run
    python gesture_deck.py                  # webcam, simulation mode (safe)
    python gesture_deck.py --live           # webcam, sends real media keys
    python gesture_deck.py --image hand.jpg # one photo
    python gesture_deck.py --backend dnn    # force the OpenCV hand-landmark mode
    python gesture_deck.py --camera 1       # another camera

Keys (click the camera window first): q or Esc quit, l live mode, d debug, s screenshot,
b learn background (simple OpenCV mode only).

## Three ways to find the hand (chosen automatically)
1. **MediaPipe** - best accuracy, 21 landmarks.
2. **OpenCV-DNN** - the same MediaPipe hand models, run by OpenCV itself (ONNX files from the
   OpenCV Zoo). Gives the same 21 landmarks and all gestures. Used when MediaPipe cannot run,
   for example on office or college computers that block its native file.
3. **Simple OpenCV** - skin colour / background learning + fingertips, only 4 gestures
   (open palm, fist, thumb up, peace = volume down). Last resort; needs steady light and
   your hand inside the yellow box.

## Features
- 21-point hand skeleton drawn on screen (white bones, red joints)
- Hold-to-trigger with a progress ring, so normal hand movement never fires actions
- Majority vote over the last 8 frames, so labels do not flicker
- Rotation-independent finger detection using joint angles
- Two hands supported, the closest hand is the controller
- Safe by default: SIMULATION mode shows an on-screen player; LIVE mode controls the PC

## How it works
1. OpenCV reads and mirrors the webcam frame.
2. A palm detector finds the hand, then a landmark model returns 21 points.
3. For each finger the angle at the middle joint decides extended or folded; thumb and
   fingertip distances decide OK sign and thumb direction.
4. The finger pattern decides the gesture (all up = open palm, all down = fist, ...).
5. A hold timer turns a stable gesture into an action.

## Not included
Wave (hello / bye) needs motion tracking over time and is not implemented.

## Credits
Palm detection and hand landmark code adapted from OpenCV Zoo (Apache License 2.0),
models converted from Google MediaPipe Hands.
