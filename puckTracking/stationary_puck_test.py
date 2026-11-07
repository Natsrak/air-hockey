"""One stationary-puck move using saved camera calibration and switch-homed Pico STATE.

No SET_POS, automatic HOME, LIMITS update, or paddle selection is sent.
Press p to preview the target and Enter to send exactly one rest-arrival MOVE.
"""
from camera_contact import main

if __name__=='__main__':
    main(use_homed_position=True)
