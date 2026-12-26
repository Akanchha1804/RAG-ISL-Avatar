Shader "ISL/StudioGlow"
{
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Background" "RenderType"="Opaque" }
        Pass
        {
            Name "EmissiveBackdrop"
            Tags { "LightMode"="UniversalForward" }
            Cull Off
            ZWrite Off
            ZTest LEqual
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            struct Attributes { float4 positionOS : POSITION; };
            struct Varyings { float4 positionCS : SV_POSITION; float4 screenPos : TEXCOORD0; };
            Varyings Vert(Attributes input)
            {
                Varyings output;
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.screenPos = ComputeScreenPos(output.positionCS);
                return output;
            }
            half4 Frag(Varyings input) : SV_Target
            {
                float2 uv = input.screenPos.xy / input.screenPos.w;
                float2 p = uv - float2(0.50, 0.56);
                p.x *= _ScreenParams.x / max(_ScreenParams.y, 1.0);
                float glow = 1.0 - smoothstep(0.0, 0.64, length(p));
                float2 side = uv - float2(0.12, 0.80);
                float accent = 1.0 - smoothstep(0.0, 0.70, length(side));
                // Self-lit colour, not a post-processing effect. Keep the
                // contrast behind fingers and faces, even at side views.
                half3 colour = half3(0.006, 0.009, 0.017)
                    + half3(0.019, 0.043, 0.054) * glow * glow
                    + half3(0.006, 0.013, 0.025) * accent * accent;
                return half4(colour, 1);
            }
            ENDHLSL
        }
    }
}