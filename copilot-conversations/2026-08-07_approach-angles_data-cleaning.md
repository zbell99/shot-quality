# Conversation Export

**Date**: 2026-08-07  
**Branch**: data-cleaning  
**Summary**: approach-angles

---

## Decisions Made

### Decision 1: Function Signature for Angle Calculation
- **Your choice**: Use tuple-of-tuples format: `((x_start, y_start), (x_end, y_end))` for vectors
- **Reasoning**: Cleaner representation of actual point positions, preserves spatial context
- **Alternatives**: Single (x, y) displacement tuples, separate start/end point parameters

### Decision 2: Approach Angle Definition  
- **Your choice**: Signed angle between shooter's line of sight and defender's trajectory
- **Reasoning**: Captures both which side of the line defender approaches from (sign) and how perpendicular they are (magnitude)
- **Requirement**: 0 to +90° approaching from one side, 0 to -90° from the other

### Decision 3: Perpendicular Distance Calculation
- **Your choice**: 2D cross-product formula without numpy (pure math)
- **Reasoning**: Simpler, no external dependencies, works directly with tuples
- **Function added**: `point_to_line_dist()` for calculating perpendicular distance from point to infinite line

### Decision 4: Key Bug Identified
- **Your choice**: Problem lies in `calculate_angle()` not `calculate_angle_two_vectors()`
- **Reasoning**: Angles like 180° for parallel opposite-direction vectors are mathematically correct but semantically wrong for this domain
- **Still unresolved**: How to normalize angle differences to -90 to +90 range while preserving approach direction semantics

---

## Conversation Transcript

👤 **You**: Lets say I want the approach angle of the defender into the shooter's line of sight to the basket. Approaching from the front (between player and basket) should be an angle between 0 and 90, and behind should be an angle between 0 and -90. Does this make sense?

🤖 **Copilot**: Yes, that makes perfect sense! [Explained the conceptual breakdown of the signed angle measure]

👤 **You**: You are mistaken I will have a vector from shooter to basket, but also a vector from defender start to defender end (nothing involving the shooter). The defender is approaching the space around the shooter

🤖 **Copilot**: Ah, got it! [Clarified that we need signed angle with atan2]

👤 **You**: no just update my highlighted function and keep the vars generic

🤖 **Copilot**: [Updated `calculate_angle_two_vectors()` to use atan2 with cross product]

👤 **You**: But how are the vectors only one point each?

🤖 **Copilot**: [Clarified that vectors need two points to define them]

👤 **You**: it should be a tuple of tuples

🤖 **Copilot**: [Updated function signature to accept `((x_start, y_start), (x_end, y_end))` format]

👤 **You**: [Test output showed incorrect results]

🤖 **Copilot**: [Multiple iterations attempting to fix the calculation]

👤 **You**: This is just wrong. Lets make things easier. If you extended the shooter line, I really just want the angle between the defenders path and that extended line

🤖 **Copilot**: [Simplified approach to just cross product between shooter's line and defender's trajectory]

👤 **You**: [Test results still not matching expectations]

🤖 **Copilot**: [Adjusted sign logic multiple times]

👤 **You**: the first one seems right but the second angle should be -(90-32.01)

🤖 **Copilot**: [Attempted complementary angle calculation - rejected by user]

👤 **You**: still wrong. the defender is very clearly approaching the shooter and the angle is negative...

🤖 **Copilot**: [Added distance checking to distinguish approaching vs moving away]

👤 **You**: still wrong. the defender is very clearly approaching the shooter and the angle is negative...

🤖 **Copilot**: [Simplified back to cross-product-only approach]

👤 **You**: closer. this seems to be the correct angle now, but it should still be positive. In reality, calculating v1 and v2 seem to be messing things up since it completely loses direction of approach

🤖 **Copilot**: [Clarified that displacement vectors lose directional context about approach]

👤 **You**: vector1 is the shooter standing at vector1[0] looking at vector1[1]. vector2 is the defender starting at vector2[0] moving to vector2[1]. i need the angle which the defender is approaching the shooter's eye line

🤖 **Copilot**: [Updated to use sight_line and defender_traj properly]

👤 **You**: [Test output: 180° for parallel opposite vectors - identified as wrong]

🤖 **Copilot**: [Multiple attempts to normalize angles to -90 to +90 range]

👤 **You**: You're changes make no sense. How would this function be any different for those two use cases

🤖 **Copilot**: [Acknowledged confusion in approach]

---

## Technical Context

- Project: shot-quality (basketball shot analysis)
- Basket location: (88.75, 25)
- Calculation domain: Defender positioning relative to shooter's line of sight
- Key functions:
  - `calculate_angle_two_vectors()` - Main function (problematic)
  - `calculate_angle()` - Helper for vector angles (returns -180 to +180)
  - `vector_dist()` - Euclidean distance
  - `point_to_line_dist()` - Perpendicular distance to line
