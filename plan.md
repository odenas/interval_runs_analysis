# Register  a new session

I'd like to register a session consisting of (1) a polar data csv and (2) metadata.

This process consists on

* a quick exploratory view of the csv data to understand if any corections are needed, if any phases need to be skipped, or the time needs to be offset. etc. I'd like to use a merimo notebook for this which does: (1) load the data (2) ask for a WorkoutConfig (3) plot the data with an interactive plot that highlights the various phases of the workout as defined by the WorkoutConfig.
* a registration of the metadata relevant to the session. This can be stored in a  simple json file called `polar_data_metadata.json` indexed by the stem of the  path to the csv.


The result of this 2 step process is that the initialization is that now we have all the information needed to initialize a TreadmillAnalytic object. Notice, that this process will replace the session_options mechanisms implemented currently.


Add a merimo notebook that executes the above user-story. Again the, steps are:
1. csv file is copied
2. notebook is fired to explore the data
3. metadata are defined
4. a notebook cell that updates `polar_data_metadata.json`



