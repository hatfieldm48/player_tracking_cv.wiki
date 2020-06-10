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

![Example Animation Cropped](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/example_animation_cropped.gif)
> made with https://ezgif.com/

* First attempt to create a stagnant visualization image of a single play
![](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_fulltime_images.png)
   * Biggest issue is that the plays start/stop time isn't tied to the hike or dead ball times
   * However, after reviewing the json file above, the play's metadata doesn't contain any information to define the time of the hike, or when the play or ball is whistled dead.
   * That's why these all look like a incoherent jumble of lines and nothing that resembles a play
   * Also note that all these images are 224x224 for optimal computer vision neural net processing
   * To programmatically identify the hike and dead ball, we'll turn to change point detection algorithms
* Change Point Detection to identify the hike and a reasonable dead ball time
   * Using the python library ruptures (https://pypi.org/project/ruptures/), we can programtically predict the time of the hike, and a rough estimate of when the ball is "dead"
   * In the below example, `ball_velocity.csv` is a table that looks like the below, where `speed` has been calculated with the Cartesian distance formula and divided by the regular time interval between each data point tracked by NextGenStats:

| time | speed |
| --- | --- |
| 22:42.7 | 0 |
| 22:42.8 | 3.132091952 |
| 22:42.9 | 1.513274595 |
| 22:43.0 | 1.118033989 |
| 22:43.1 | 1.802775638 |

```
import matplotlib.pyplot as plt
import ruptures as rpt
import pandas as pd
import numpy as np

# load data
example_csv = 'ball_velocity.csv'
df = pd.read_csv(example_csv)
speed_signal = np.array(df['speed']).reshape(-1,1)
speed_breakpts = 2

# predict
speed_detection = rpt.Pelt(model="rbf").fit(speed_signal)
speed_result = speed_detection.predict(pen=10)

# display
rpt.display(speed_signal, [155,242], speed_result)
plt.show()
```

![](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_ruptures.PNG)

* In the above image for this example, the y axis is showing the ball speed, and the x axis is time. The blue and red sections represent the true points of the hike and dead ball times, and the dotted black lines are the prediction from the algorithm. While this example looks really accurate, we can see in the below example that the prediction is not as neat.

![](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_ruptures_err.PNG)

* This is the ball velocity from a play where the pass is intercepted and returned. Additionally, after the player who intercepted the pass is tackled, they continue to celebrate by running around with the ball, all of which is included in the play's location tracking. The ruptures algorithm again correctly predicts the hike, but it then predicts 4 additional break points along the way
* Running the ruptures change point prediction algorithm for all of the sample plays we have yields the following results:

| Number of Break Points | Count |
| --- | --- |
|0 Break(s) | 8 |
|1 Break(s) |123|
|2 Break(s) |290|
|3 Break(s) |144|
|4 Break(s) |41|
|5 Break(s) |10|
|6 Break(s) |2|
|7 Break(s) |2|

* And to best utilize these results without too much additional work, we'll implement the following logic, where `N` is the number of break points predicted
   * If N==0: then don't use this image
   * If N==1: then use that as the hike/start, and the last time as the end
   * If N==2: good to go
   * If N==3+, use the 3rd one for all of them


* Second attempt to create a stagnant visualization image of a single play using those times
   * The below images show the play tracks where the time starts at the hike and ends at a reasonably predicted dead ball point
   * Visually we can see pretty quickly these are a better representation of the valuable data

![Solid Track Lines Hike Only](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_hiketime_images.png)

* Next, what if we tried to encode more information into these images, like the velocity of the players or ball, or the time at which they were at a given x,y location
   * We could do this by incorporating a gradient into the colors of the home, away, and ball by using a colormap with the data of interest.
   * The play images below incorporate linear color maps from dark red/blue to white accordingly only to the time at position. This is a really simple visualization component, that might not add much value as is, but demonstrates how we can encode further information via the color of the tracks.

![From Hike Color Gradient](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_hiketime_playerspeed.png)

## Computer Vision to Predict Type of Play

* Using fastai, and the play images outlined above, we can try to create a classification model to predict if this play is either a run or a pass, real simple
* We'll be creating each play image with the naming convention of either `pass_N.png` or `run_N.png`, based on the play type, and a nominal counting id

* Loading in the Data

```
from fastai.vision import *
from fastai.metrics import error_rate

path_img = 'C:/path/to/play_images/'
fnames = get_image_files(path_img)
pat = r'/([^/]+)_\d+.png$'

data = ImageDataBunch.from_name_re(path_img, fnames, pat, ds_tfms=get_transforms(), size=224, bs=bs).normalize(imagenet_stats)
```

* Train the model

```
learn = cnn_learner(data, models.resnet34, metrics=error_rate)
learn.fit_one_cycle(4)
learn.save('stage-1-224-ballspeed')
```

* Evaluate the results

```
interp = ClassificationInterpretation.from_learner(learn)
losses,idxs = interp.top_losses()

interp.plot_top_losses(9, figsize=(15,11))
interp.plot_confusion_matrix(figsize=(12,12), dpi=60)
```

* Try 1: forgot to make the images as 224x224
   * On the first try through implementing a fastai classification neural network, I had actually forgotten that the performance would be optimized for a 224x224 set of images. The images I first tested on were just a size similar to what the above animation shows.
   * Results

| epoch | error_rate |
|---|---|
| 0 | 0.319672 |
| 1 | 0.278689|
| 2 | 0.237705|
| 3 | 0.245902|

* Try 2: the correct size
   * The next set of results show the improvement from using the exact same visualizations, but just formatting the exported images to be 224x224
   * Results

| epoch | error_rate
| 0 | 0.213115
| 1 | 0.180328
| 2 | 0.188525
| 3 | 0.196721

* Try 3: theory that there's too much "noise", so just plot the ball path
   * The visualizations being feed into the network's training are the same ones that are displayed above, from predicted hike to dead ball times, and using single color lines to display the home team, away team, and ball. It seems possible that the image is just filled with unnecessary noise.
   * As a response, we'll try training a network on images with just the ball's track path, as seen below
   * Results

![Hiketime Ball Only](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_hiketime_ballonly.png)

|epoch | error_rate|
|---|---|
| 0| 0.229508|
| 1| 0.286885|
| 2| 0.196721|
| 3| 0.204918|

* Try 4: include the ball's velocity as a colormap (code from the gradient lien)
   * As we can see, that really didn't do any better, but what if we take the now simple image, and add in more information by color encoding the ball's velocity, as seen below
   * Results

![Hiketime Ball Speed](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_hiketime_ballspeed.png)

|epoch | error_rate|
|---|---|
| 0| 0.098361|
| 1| 0.057377|
| 2| 0.098361|
| 3| 0.057377|

* This last training result looks great. After 4 epochs, we've got an error rate of 5.7%. Now we can use the code from the above `Evaluate the Results` section to see where this network is still displaying the error:

![Confusion Matrix](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_confusion_matrix.png)

![Visual Errors](https://github.com/hatfieldm48/player_tracking_cv/blob/master/wiki_files/wiki_prediction-actual-loss-probability.PNG)
