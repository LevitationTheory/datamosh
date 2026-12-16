#include "FFGLDatamosh.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <string>
using namespace ffglex;

enum ParamIndex : FFUInt32
{
	P_OPACITY = 0,   // standard mixer opacity (Dest <-> result)
	P_MOSH,          // clean top layer <-> moshed picture
	P_DROP_I,        // hold: drop all I-frames (the key performance gesture)
	P_INSERT_I,      // event: insert a single I-frame now
	P_I_SOURCE,      // which layer an I-frame is taken from (0 = pixel layer, 1 = motion layer)
	P_I_RATE,        // GOP: 1 = every frame (clean), 0 = never
	P_HEAL,          // soft pull of the picture back to the I-frame source
	P_GAIN,          // motion vector gain (0..4x)
	P_REPEAT_P,      // hold: freeze motion vectors and re-apply them every frame (bloom)
	P_SUSTAIN,       // vector inertia: motion keeps going after the source stops moving
	P_RESIDUAL,      // how much of the real frame difference leaks into the picture
	P_BLOCK,         // macroblock size 8 / 16 / 32 / 64
	P_SEARCH,        // motion search range
	P_GATE,          // ignore motion smaller than this
	P_BLOCKY,        // hard macroblocks <-> smooth melt
	P_CHROMA,        // chroma lags/overshoots luma
	P_CORRUPT,       // random bit-error vectors
	P_SWAP,          // swap pixel layer / motion layer
	P_RESET,         // event: reset everything + I-frame
	P_VECTORS,       // debug: show the motion vectors
	P_COUNT
};

static CFFGLPluginInfo PluginInfo(
	PluginFactory< FFGLDatamosh >,// Create method
	"DMSH",                       // Plugin unique ID of maximum length 4.
	"Datamosh",                   // Plugin name
	2,                            // API major version number
	1,                            // API minor version number
	1,                            // Plugin major version number
	0,                            // Plugin minor version number
	FF_MIXER,                     // Plugin type
	"Codec-style datamosh between two layers: dropped I-frames, motion vector smear, bloom and melt",
	"Datamosh mixer for Resolume" // About
);

// ---------------------------------------------------------------------------------------------------------------
// Shaders (GLSL 4.10 core: the maximum on macOS)
// ---------------------------------------------------------------------------------------------------------------
static const char kVertexShader[] = R"(#version 410 core
layout( location = 0 ) in vec4 vPosition;
layout( location = 1 ) in vec2 vUV;
out vec2 uv;
void main()
{
	gl_Position = vPosition;
	uv = vUV;
}
)";

static const char kFragHeader[] = "#version 410 core\n";

// Copy an input layer into a normalised texture (UV 0..1 == the whole picture)
static const char kCopyFrag[] = R"(
uniform sampler2D srcTex;
uniform vec2 MaxUV;
in vec2 uv;
out vec4 fragColor;
void main()
{
	fragColor = texture( srcTex, uv * MaxUV );
}
)";

// Block matching motion estimation.  One fragment == one macroblock.
//   cur( x ) ~= prev( x - d )   ->   d is the motion of the content (in UV units)
static const char kMotionFrag[] = R"(
uniform sampler2D curTex;
uniform sampler2D prevTex;
uniform sampler2D mvOld;
uniform vec2  Res;
uniform float BlockPx;
uniform float StepPx;
uniform float Gain;
uniform float Sustain;
uniform float GatePx;
uniform float Corrupt;
uniform float Seed;
uniform int   Estimate;
uniform int   ClearState;

in vec2 uv;
out vec4 fragMV;

float luma( vec3 c )
{
	return dot( c, vec3( 0.299, 0.587, 0.114 ) );
}
vec2 hash22( vec2 p )
{
	vec3 p3 = fract( vec3( p.xyx ) * vec3( 0.1031, 0.1030, 0.0973 ) );
	p3 += dot( p3, p3.yzx + 33.33 );
	return fract( ( p3.xx + p3.yz ) * p3.zy );
}
vec2 samplePos( vec2 origin, int k )
{
	vec2 o = ( vec2( float( k % 4 ), float( k / 4 ) ) + 0.5 ) * ( BlockPx * 0.25 );
	return ( origin + o ) / Res;
}

void main()
{
	ivec2 cell = ivec2( gl_FragCoord.xy );
	vec2 mv    = ( ClearState == 1 ) ? vec2( 0.0 ) : texelFetch( mvOld, cell, 0 ).xy;

	if( Estimate == 1 )
	{
		vec2 origin = vec2( cell ) * BlockPx;
		float cur[ 16 ];
		for( int k = 0; k < 16; k++ )
			cur[ k ] = luma( texture( curTex, samplePos( origin, k ) ).rgb );

		float best   = 1e9;
		vec2 bestOff = vec2( 0.0 );
		for( int j = -4; j <= 4; j++ )
		{
			for( int i = -4; i <= 4; i++ )
			{
				vec2 stepv = vec2( float( i ), float( j ) );
				vec2 offUV = stepv * StepPx / Res;
				float sad  = 0.0;
				for( int k = 0; k < 16; k++ )
					sad += abs( cur[ k ] - luma( texture( prevTex, samplePos( origin, k ) - offUV ).rgb ) );
				//Small bias towards "no motion" so flat areas don't jitter.
				sad = sad / 16.0 + 0.004 * length( stepv );
				if( sad < best )
				{
					best    = sad;
					bestOff = stepv * StepPx;
				}
			}
		}

		if( length( bestOff ) < GatePx )
			bestOff = vec2( 0.0 );

		vec2 raw = bestOff / Res * Gain;
		mv       = mix( raw, mv, Sustain );
	}

	if( Corrupt > 0.0 )
	{
		vec2 h = hash22( vec2( cell ) + Seed );
		if( h.x < Corrupt * 0.12 )
		{
			vec2 r = hash22( vec2( cell ) * 1.618 + Seed * 7.0 ) - 0.5;
			mv += r * ( BlockPx * 3.0 * Corrupt ) / Res;
		}
	}

	mv     = clamp( mv, vec2( -0.35 ), vec2( 0.35 ) );
	fragMV = vec4( mv, 0.0, 1.0 );
}
)";

// Shared: fetch the motion vector for a pixel, anywhere between hard macroblocks and a smooth field.
static const char kMvFetch[] = R"(
uniform sampler2D mvTex;
uniform vec2  Res;
uniform vec2  GridSize;
uniform float BlockPx;
uniform float Blocky;

vec2 mvAt( ivec2 c )
{
	return texelFetch( mvTex, clamp( c, ivec2( 0 ), ivec2( GridSize ) - 1 ), 0 ).xy;
}
vec2 fetchMV( vec2 p )
{
	vec2 g         = p * Res / BlockPx;
	vec2 nearestMV = mvAt( ivec2( floor( g ) ) );
	vec2 gs        = g - 0.5;
	ivec2 c0       = ivec2( floor( gs ) );
	vec2 f         = fract( gs );
	vec2 smoothMV  = mix( mix( mvAt( c0 ), mvAt( c0 + ivec2( 1, 0 ) ), f.x ),
                         mix( mvAt( c0 + ivec2( 0, 1 ) ), mvAt( c0 + ivec2( 1, 1 ) ), f.x ), f.y );
	return mix( smoothMV, nearestMV, Blocky );
}
)";

// The "decoder": predicted = warp( old picture, motion ); picture = predicted + residual; then I-frame refresh.
static const char kCanvasFrag[] = R"(
uniform sampler2D canvasTex;
uniform sampler2D curTex;
uniform sampler2D prevTex;
uniform sampler2D srcA;
uniform vec2  MaxUVA;
uniform float Residual;
uniform float Chroma;
uniform float Refresh;
uniform float ISource;

in vec2 uv;
out vec4 fragColor;

vec3 rgb2ycc( vec3 c )
{
	return vec3( dot( c, vec3( 0.299, 0.587, 0.114 ) ),
	             dot( c, vec3( -0.168736, -0.331264, 0.5 ) ),
	             dot( c, vec3( 0.5, -0.418688, -0.081312 ) ) );
}
vec3 ycc2rgb( vec3 y )
{
	return vec3( y.x + 1.402 * y.z, y.x - 0.344136 * y.y - 0.714136 * y.z, y.x + 1.772 * y.y );
}

void main()
{
	vec2 mv = fetchMV( uv );

	//Prediction: luma follows the vectors, chroma follows them with extra lag/overshoot (chroma bleed).
	vec4 cy   = texture( canvasTex, uv - mv );
	vec4 cc   = texture( canvasTex, uv - mv * ( 1.0 + Chroma * 2.0 ) );
	vec3 y1   = rgb2ycc( cy.rgb );
	vec3 y2   = rgb2ycc( cc.rgb );
	vec4 pred = vec4( ycc2rgb( vec3( y1.x, y2.y, y2.z ) ), cy.a );

	//Residual: what the motion alone could not explain in the motion layer.
	vec4 cur   = texture( curTex, uv );
	vec4 predB = texture( prevTex, uv - mv );
	vec4 col   = pred + Residual * ( cur - predB );

	//I-frame: a full, standalone picture replaces the accumulated one.
	vec4 iframe = mix( texture( srcA, uv * MaxUVA ), cur, ISource );
	col         = mix( col, iframe, Refresh );

	col.a   = clamp( col.a, 0.0, 1.0 );
	col.rgb = clamp( col.rgb, vec3( 0.0 ), vec3( col.a ) );
	fragColor = col;
}
)";

static const char kOutputFrag[] = R"(
uniform sampler2D canvasTex;
uniform sampler2D cleanTex;
uniform sampler2D destTex;
uniform vec2  MaxUVDest;
uniform float Mosh;
uniform float Opacity;
uniform float ShowVec;
uniform float VecRange;

in vec2 uv;
out vec4 fragColor;

void main()
{
	vec4 canvas = texture( canvasTex, uv );
	vec4 clean  = texture( cleanTex, uv );
	vec4 dest   = texture( destTex, uv * MaxUVDest );
	vec4 result = mix( clean, canvas, Mosh );

	if( ShowVec > 0.5 )
	{
		vec2 m  = clamp( fetchMV( uv ) * Res / VecRange, vec2( -1.0 ), vec2( 1.0 ) );
		vec3 vc = vec3( 0.5 + 0.5 * m.x, 0.5 + 0.5 * m.y, 0.5 );
		result  = vec4( mix( canvas.rgb * 0.4, vc, 0.6 ), 1.0 );
	}

	fragColor = mix( dest, result, Opacity );
}
)";

// ---------------------------------------------------------------------------------------------------------------

static inline void BindTexture( int unit, GLuint tex )
{
	glActiveTexture( GL_TEXTURE0 + unit );
	glBindTexture( GL_TEXTURE_2D, tex );
}

FFGLDatamosh::FFGLDatamosh()
{
	//Defaults must be in place before SetParamInfof, which reads them back through GetFloatParameter.
	std::fill( std::begin( params ), std::end( params ), 0.0f );
	params[ P_OPACITY ]  = 1.0f;
	params[ P_MOSH ]     = 1.0f;
	params[ P_I_SOURCE ] = 0.0f;
	params[ P_I_RATE ]   = 1.0f;
	params[ P_GAIN ]     = 0.25f;// x1.0
	params[ P_SUSTAIN ]  = 0.5f;
	params[ P_RESIDUAL ] = 0.0f;
	params[ P_BLOCK ]    = 0.3f;// 16 px
	params[ P_SEARCH ]   = 0.5f;
	params[ P_GATE ]     = 0.05f;
	params[ P_BLOCKY ]   = 0.8f;
	params[ P_CHROMA ]   = 0.2f;

	SetMinInputs( 2 );
	SetMaxInputs( 2 );

	//Parameter names are at most 16 characters.
	SetParamInfof( P_OPACITY, "Opacity", FF_TYPE_STANDARD );
	SetParamInfof( P_MOSH, "Mosh", FF_TYPE_STANDARD );
	SetParamInfo( P_DROP_I, "Drop I-Frames", FF_TYPE_BOOLEAN, false );
	SetParamInfof( P_INSERT_I, "Insert I-Frame", FF_TYPE_EVENT );
	SetParamInfof( P_I_SOURCE, "I-Frame Source", FF_TYPE_STANDARD );
	SetParamInfof( P_I_RATE, "I-Frame Rate", FF_TYPE_STANDARD );
	SetParamInfof( P_HEAL, "Heal", FF_TYPE_STANDARD );
	SetParamInfof( P_GAIN, "Motion Gain", FF_TYPE_STANDARD );
	SetParamInfo( P_REPEAT_P, "Repeat P-Frame", FF_TYPE_BOOLEAN, false );
	SetParamInfof( P_SUSTAIN, "Vector Sustain", FF_TYPE_STANDARD );
	SetParamInfof( P_RESIDUAL, "Residual", FF_TYPE_STANDARD );
	SetParamInfof( P_BLOCK, "Block Size", FF_TYPE_STANDARD );
	SetParamInfof( P_SEARCH, "Search Range", FF_TYPE_STANDARD );
	SetParamInfof( P_GATE, "Motion Gate", FF_TYPE_STANDARD );
	SetParamInfof( P_BLOCKY, "Blockiness", FF_TYPE_STANDARD );
	SetParamInfof( P_CHROMA, "Chroma Drift", FF_TYPE_STANDARD );
	SetParamInfof( P_CORRUPT, "Corruption", FF_TYPE_STANDARD );
	SetParamInfo( P_SWAP, "Swap Layers", FF_TYPE_BOOLEAN, false );
	SetParamInfof( P_RESET, "Reset", FF_TYPE_EVENT );
	SetParamInfo( P_VECTORS, "Show Vectors", FF_TYPE_BOOLEAN, false );

	FFGLLog::LogToHost( "Created Datamosh mixer" );
}

FFResult FFGLDatamosh::InitGL( const FFGLViewportStruct* vp )
{
	const std::string header( kFragHeader );
	if( !copyShader.Compile( kVertexShader, header + kCopyFrag ) ||
	    !motionShader.Compile( kVertexShader, header + kMotionFrag ) ||
	    !canvasShader.Compile( kVertexShader, header + kMvFetch + kCanvasFrag ) ||
	    !outputShader.Compile( kVertexShader, header + kMvFetch + kOutputFrag ) )
	{
		DeInitGL();
		return FF_FAIL;
	}
	if( !quad.Initialise() )
	{
		DeInitGL();
		return FF_FAIL;
	}

	//Use base-class init as success result so that it retains the viewport.
	FFResult result = CFFGLPlugin::InitGL( vp );
	if( result != FF_SUCCESS )
		return result;

	targetsReady = false;
	firstFrame   = true;
	return FF_SUCCESS;
}

FFResult FFGLDatamosh::DeInitGL()
{
	ReleaseTargets();
	copyShader.FreeGLResources();
	motionShader.FreeGLResources();
	canvasShader.FreeGLResources();
	outputShader.FreeGLResources();
	quad.Release();
	return FF_SUCCESS;
}

void FFGLDatamosh::ReleaseTargets()
{
	for( int i = 0; i < 2; i++ )
	{
		frameFbo[ i ].Release();
		canvasFbo[ i ].Release();
		mvFbo[ i ].Release();
	}
	targetsReady = false;
}

void FFGLDatamosh::ClearTarget( FFGLFBO& fbo )
{
	ScopedFBOBinding binding( fbo.GetGLID(), ScopedFBOBinding::RB_REVERT );
	glClearColor( 0.0f, 0.0f, 0.0f, 0.0f );
	glClear( GL_COLOR_BUFFER_BIT );
}

bool FFGLDatamosh::AllocateTargets( int w, int h )
{
	ReleaseTargets();

	//Smallest macroblock is 8 px, so a w/8 x h/8 texture can hold the vector field for every block size.
	const int mvW = ( w + 7 ) / 8;
	const int mvH = ( h + 7 ) / 8;

	for( int i = 0; i < 2; i++ )
	{
		if( !frameFbo[ i ].Initialise( w, h, GL_RGBA8 ) ||
		    !canvasFbo[ i ].Initialise( w, h, GL_RGBA16F ) ||
		    !mvFbo[ i ].Initialise( mvW, mvH, GL_RGBA16F ) )
		{
			ReleaseTargets();
			return false;
		}
		ClearTarget( frameFbo[ i ] );
		ClearTarget( canvasFbo[ i ] );
		ClearTarget( mvFbo[ i ] );
	}

	targetW      = w;
	targetH      = h;
	targetsReady = true;
	firstFrame   = true;
	frameCur = canvasCur = mvCur = 0;
	return true;
}

FFResult FFGLDatamosh::ProcessOpenGL( ProcessOpenGLStruct* pGL )
{
	if( pGL->numInputTextures < 2 || pGL->inputTextures[ 0 ] == nullptr || pGL->inputTextures[ 1 ] == nullptr )
		return FF_FAIL;

	const int w = (int)currentViewport.width;
	const int h = (int)currentViewport.height;
	if( w <= 0 || h <= 0 )
		return FF_FAIL;
	if( !targetsReady || w != targetW || h != targetH )
	{
		if( !AllocateTargets( w, h ) )
			return FF_FAIL;
	}

	// ---- Roles ---------------------------------------------------------------------------------------------
	const bool swap          = params[ P_SWAP ] > 0.5f;
	FFGLTextureStruct* texA  = pGL->inputTextures[ swap ? 1 : 0 ];// pixel layer  (the old scene)
	FFGLTextureStruct* texB  = pGL->inputTextures[ swap ? 0 : 1 ];// motion layer (the new scene)
	FFGLTextureStruct* texD  = pGL->inputTextures[ 0 ];           // layers below, for Opacity
	const FFGLTexCoords maxA = GetMaxGLTexCoords( *texA );
	const FFGLTexCoords maxB = GetMaxGLTexCoords( *texB );
	const FFGLTexCoords maxD = GetMaxGLTexCoords( *texD );

	// ---- Parameter mapping ---------------------------------------------------------------------------------
	static const float kBlockSizes[ 4 ] = { 8.0f, 16.0f, 32.0f, 64.0f };
	const int blockIndex = ( std::min )( 3, ( std::max )( 0, (int)( params[ P_BLOCK ] * 4.0f ) ) );
	const float blockPx  = kBlockSizes[ blockIndex ];
	const float stepPx   = 1.0f + params[ P_SEARCH ] * 7.0f;// search is +-4 steps -> 4..32 px
	const float gain     = params[ P_GAIN ] * 4.0f;
	const float sustain  = params[ P_SUSTAIN ] * 0.995f;
	const float gatePx   = params[ P_GATE ] * stepPx * 3.0f;
	const float gridW    = std::ceil( (float)w / blockPx );
	const float gridH    = std::ceil( (float)h / blockPx );
	const bool dropI     = params[ P_DROP_I ] > 0.5f;
	const bool repeatP   = params[ P_REPEAT_P ] > 0.5f;
	const float rate     = params[ P_I_RATE ];

	// ---- Bookkeeping ---------------------------------------------------------------------------------------
	frameCounter++;
	const bool reseed  = firstFrame || resetPending || swap != lastSwap;
	const bool clearMv = reseed || blockIndex != lastBlockIndex;

	// I-frame refresh amount for this frame (1 = full keyframe, 0 = none)
	float refresh = 0.0f;
	if( !dropI )
	{
		if( rate > 0.001f )
		{
			const int gop = (int)std::lround( 1.0f + ( 1.0f - rate ) * ( 1.0f - rate ) * 299.0f );// 1..300 frames
			if( ( frameCounter % (unsigned int)( std::max )( 1, gop ) ) == 0 )
				refresh = 1.0f;
		}
		refresh = ( std::max )( refresh, params[ P_HEAL ] * params[ P_HEAL ] * 0.35f );
	}
	if( reseed || insertPending )
		refresh = 1.0f;

	// ---- GL state ------------------------------------------------------------------------------------------
	GLint savedViewport[ 4 ];
	glGetIntegerv( GL_VIEWPORT, savedViewport );
	const GLboolean blendWasOn = glIsEnabled( GL_BLEND );
	const GLboolean depthWasOn = glIsEnabled( GL_DEPTH_TEST );
	glDisable( GL_BLEND );
	glDisable( GL_DEPTH_TEST );

	// ---- Pass 1: normalise the motion layer into the "current frame" buffer --------------------------------
	frameCur = 1 - frameCur;//the old current becomes the previous frame
	{
		const int passes = reseed ? 2 : 1;//on a reseed, make previous == current so there's no bogus motion
		for( int p = 0; p < passes; p++ )
		{
			FFGLFBO& target = frameFbo[ p == 0 ? frameCur : 1 - frameCur ];
			ScopedFBOBinding fboBinding( target.GetGLID(), ScopedFBOBinding::RB_REVERT );
			glViewport( 0, 0, w, h );
			ScopedShaderBinding shaderBinding( copyShader.GetGLID() );
			BindTexture( 0, texB->Handle );
			copyShader.Set( "srcTex", 0 );
			copyShader.Set( "MaxUV", maxB.s, maxB.t );
			quad.Draw();
		}
	}
	const GLuint curTex  = frameFbo[ frameCur ].GetTextureInfo().Handle;
	const GLuint prevTex = frameFbo[ 1 - frameCur ].GetTextureInfo().Handle;

	// ---- Pass 2: motion estimation / vector state ----------------------------------------------------------
	{
		FFGLFBO& target = mvFbo[ 1 - mvCur ];
		ScopedFBOBinding fboBinding( target.GetGLID(), ScopedFBOBinding::RB_REVERT );
		glViewport( 0, 0, (GLsizei)gridW, (GLsizei)gridH );
		ScopedShaderBinding shaderBinding( motionShader.GetGLID() );
		BindTexture( 0, curTex );
		BindTexture( 1, prevTex );
		BindTexture( 2, mvFbo[ mvCur ].GetTextureInfo().Handle );
		motionShader.Set( "curTex", 0 );
		motionShader.Set( "prevTex", 1 );
		motionShader.Set( "mvOld", 2 );
		motionShader.Set( "Res", (float)w, (float)h );
		motionShader.Set( "BlockPx", blockPx );
		motionShader.Set( "StepPx", stepPx );
		motionShader.Set( "Gain", gain );
		motionShader.Set( "Sustain", sustain );
		motionShader.Set( "GatePx", gatePx );
		motionShader.Set( "Corrupt", params[ P_CORRUPT ] );
		motionShader.Set( "Seed", (float)( frameCounter % 1024u ) * 0.37f );
		motionShader.Set( "Estimate", repeatP ? 0 : 1 );
		motionShader.Set( "ClearState", clearMv ? 1 : 0 );
		quad.Draw();
	}
	mvCur = 1 - mvCur;
	const GLuint mvTex = mvFbo[ mvCur ].GetTextureInfo().Handle;

	// ---- Pass 3: advect the persistent picture -------------------------------------------------------------
	{
		FFGLFBO& target = canvasFbo[ 1 - canvasCur ];
		ScopedFBOBinding fboBinding( target.GetGLID(), ScopedFBOBinding::RB_REVERT );
		glViewport( 0, 0, w, h );
		ScopedShaderBinding shaderBinding( canvasShader.GetGLID() );
		BindTexture( 0, canvasFbo[ canvasCur ].GetTextureInfo().Handle );
		BindTexture( 1, curTex );
		BindTexture( 2, prevTex );
		BindTexture( 3, mvTex );
		BindTexture( 4, texA->Handle );
		canvasShader.Set( "canvasTex", 0 );
		canvasShader.Set( "curTex", 1 );
		canvasShader.Set( "prevTex", 2 );
		canvasShader.Set( "mvTex", 3 );
		canvasShader.Set( "srcA", 4 );
		canvasShader.Set( "MaxUVA", maxA.s, maxA.t );
		canvasShader.Set( "Res", (float)w, (float)h );
		canvasShader.Set( "GridSize", gridW, gridH );
		canvasShader.Set( "BlockPx", blockPx );
		canvasShader.Set( "Blocky", params[ P_BLOCKY ] );
		canvasShader.Set( "Residual", params[ P_RESIDUAL ] );
		canvasShader.Set( "Chroma", params[ P_CHROMA ] );
		canvasShader.Set( "Refresh", refresh );
		canvasShader.Set( "ISource", params[ P_I_SOURCE ] );
		quad.Draw();
	}
	canvasCur = 1 - canvasCur;

	// ---- Pass 4: final output into the host's framebuffer --------------------------------------------------
	glViewport( savedViewport[ 0 ], savedViewport[ 1 ], savedViewport[ 2 ], savedViewport[ 3 ] );
	{
		ScopedShaderBinding shaderBinding( outputShader.GetGLID() );
		BindTexture( 0, canvasFbo[ canvasCur ].GetTextureInfo().Handle );
		BindTexture( 1, curTex );
		BindTexture( 2, texD->Handle );
		BindTexture( 3, mvTex );
		outputShader.Set( "canvasTex", 0 );
		outputShader.Set( "cleanTex", 1 );
		outputShader.Set( "destTex", 2 );
		outputShader.Set( "mvTex", 3 );
		outputShader.Set( "MaxUVDest", maxD.s, maxD.t );
		outputShader.Set( "Res", (float)w, (float)h );
		outputShader.Set( "GridSize", gridW, gridH );
		outputShader.Set( "BlockPx", blockPx );
		outputShader.Set( "Blocky", params[ P_BLOCKY ] );
		outputShader.Set( "Mosh", params[ P_MOSH ] );
		outputShader.Set( "Opacity", params[ P_OPACITY ] );
		outputShader.Set( "ShowVec", params[ P_VECTORS ] );
		outputShader.Set( "VecRange", stepPx * 4.0f );
		quad.Draw();
	}

	// ---- Leave the context the way we found it ------------------------------------------------------------
	for( int unit = 4; unit >= 0; unit-- )
		BindTexture( unit, 0 );//unit 0 is left active last
	if( blendWasOn )
		glEnable( GL_BLEND );
	if( depthWasOn )
		glEnable( GL_DEPTH_TEST );

	firstFrame     = false;
	insertPending  = false;
	resetPending   = false;
	lastBlockIndex = blockIndex;
	lastSwap       = swap;
	return FF_SUCCESS;
}

FFResult FFGLDatamosh::SetFloatParameter( unsigned int index, float value )
{
	if( index >= P_COUNT )
		return FF_FAIL;

	//Events fire on the rising edge.
	if( index == P_INSERT_I && value > 0.5f && params[ index ] <= 0.5f )
		insertPending = true;
	if( index == P_RESET && value > 0.5f && params[ index ] <= 0.5f )
		resetPending = true;

	params[ index ] = value;
	return FF_SUCCESS;
}

float FFGLDatamosh::GetFloatParameter( unsigned int index )
{
	if( index >= P_COUNT )
		return 0.0f;
	return params[ index ];
}
