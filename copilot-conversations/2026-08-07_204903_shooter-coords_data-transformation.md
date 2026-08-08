**Date**: 2026-08-07 20:49:03  
**Branch**: data-transformation  
**Summary**: shooter-coords  

---

## Decisions

### Decision: Merge Shooter Tracking Data Using Slot-Based Column Mapping
- **Your choice:** Implement a helper function to extract shooter tracking coordinates based on their slot number, then merge into model_df for both first and last frame positions
- **Reasoning:** Need to dynamically select the correct player columns (e.g., Player01X, Player02Y) based on each shooter's slot assignment, then capture their position at both shot start and shot release
- **Result:** Full implementation with extract_shooter_coords() function that properly queries tracking data and merges coordinates into model_df

---

## Conversation Transcript

👤 **You:** I need to merge the tracking data from the specific shooter based on the columns from the helper for each row

🤖 **Copilot:** I reviewed the code structure and identified that `slot_to_tracking_col_names()` maps slot numbers to tracking column names (e.g., slot 1 → Player01X/Player01Y, slot 10 → Player10X/Player10Y). The initial code was calling this function but not actually merging the data. I replaced the incomplete logic with:

1. A helper function `extract_shooter_coords()` that uses the slot_to_tracking_col_names() helper to get correct column names and retrieves the shooter's X,Y coordinates for each shot
2. Two coordinate sets - one for first frame (shot start) and one for last frame (shot release)
3. Proper merging into model_df with columns: ShooterFirstX, ShooterFirstY, ShooterLastX, ShooterLastY

The implementation now handles dynamic column selection based on each shooter's slot and properly merges their tracking positions into the model dataframe.

👤 **You:** (Confirmed the implementation by running the updated script - exit code 0, successful execution)

🤖 **Copilot:** The script executed successfully. The model_df now contains the merged shooter tracking coordinates at both the first and last frames, enabling downstream analysis of shooter positioning and movement during shots.
