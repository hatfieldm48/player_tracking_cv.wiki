## Overview of the Player Tracking Data

* The data used here is a sample of the NFL Next Gen Stats player tracking data from the following games in the 2018 season:
   * Week 1: Rams - Raiders
   * Week 1: Jaguars - Patriots
   * Week 2: Ravens - Bengals 
   * Week 2: Eagles - Buccaneers
   * Week 2: Redskins - Colts
* Each game has an individual json file for each play, where all 22 players and the ball have their field location tracked in yards at every 0.10 second interval

```
{
  "play_tracking": {
    "game": {
      < Overview data of the game, when it took place, who played, ... >
    },
    "play": {
      < Overview of the play, where on the field it was, time remaining in the game, who was in possession, play type, and a description of what happened. >
    },
    "ball": {
      "tracking": [ list of dictionarys with x, y, and time, at 0.10 second intervals ],
    },
    "home": {
      "players": [
        < An entry for all 11 players on the home team
        "tracking": { x, y, time}
      ]
    },
    "away": {
      "players": [
        < An entry for all 11 players on the home team
        "tracking": { x, y, time}
      ]
    }
  }
}
```

## Visualization of the Player Tracking Data

* Formatting the json file into a pandas dataframe

```
'''
A function to organize all the data required to visualize
one play of NGS player tracking data
10/1/2018 Update: the new parameter f_names, allows for the visualization
  of multiple plays. The list should be pre ordered, which can be 
  accomplished using the order_plays function
'''
def extract_player_tracking_data(f_name = '', f_names = []):
  ...
  ...
  ...
  return df_all_tracking, times
```

* Visualizing the play as an animation to get a sense of what's going on

![Example Animation Cropped](https://github.com/hatfieldm48/player_tracking_cv/blob/master/example_animation_cropped.gif)
> made with https://ezgif.com/

* First attempt to create a stagnant visualization image of a single play
![](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_fulltime_images.png)
   * Biggest issue is that the plays start/stop time isn't tied to the hike or dead ball times
   * That's why these all look like a incoherent jumble of lines and nothing that resembles a play
   * Also note that all these images are 224x224 for optimal computer vision neural net processing
* Change Point Detection to identify the hike and a reasonable dead ball time
* Second attempt to create a stagnant visualization image of a single play using those times
   * Solid track lines v Gradient track lines
* Create images of all the plays

## Computer Vision to Predict Type of Play

* Using fastai, and the play images we just generated, try to create a classification model to predict if this play is either a run or a pass, real simple
* Try 1: forgot to make the images as 224x224
* Try 2: the correct size
* Try 3: theory that there's too much "noise", so just plot the ball path
* Try 4: include the ball's velocity as a colormap (code from the gradient lien)
