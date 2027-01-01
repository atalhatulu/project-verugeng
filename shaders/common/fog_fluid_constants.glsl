// Project Verugeng — Shared world-space fluid fog volume grid resolution.
// The world-space domain (origin/size) is supplied via push constants so a
// dedicated small lab scene and the full terrain map can share the same solver.

#ifndef VERUGENG_FOG_FLUID_CONSTANTS_GLSL
#define VERUGENG_FOG_FLUID_CONSTANTS_GLSL

const ivec3 FOG_FLUID_RES = ivec3(128, 32, 128);

#endif
