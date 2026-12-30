#pragma once

#include "Kismet/BlueprintFunctionLibrary.h"
#include "CreateMHTextureProbe.generated.h"

class UMaterialInterface;
class UTexture2D;
class UTexture;

/** Editor-only, transient texture controls and scoped render statistics. */
UCLASS()
class CREATEMETAHUMANBRIDGE_API UCreateMHTextureProbe : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()

public:
    /** Check the drawn material on the render thread without permitting a default fallback. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static bool PortraitMaterialReady(UMaterialInterface* Material);

    /** Read actual render proxy selection and shader availability. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static FString ReadPortraitMaterial(UMaterialInterface* Material);

    /** Temporary constant-colour mip chain to measure the level sampled through native skin. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static UTexture2D* PortraitMipChart(int32 Size, bool bVirtual, int32 FixedLevel = -1);

    /** Freeze one 2D asset or render target into a private, independently compiled texture. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static UTexture2D* FreezePortraitTexture(UTexture* Source, UTexture2D* Sampler, bool bVirtual);

    /** Observe the compiled representation, mip count, source digest and resident allocation. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static FString ReadPortraitTexture(UTexture2D* Texture);

    /** Only one editor-wide series can be active. A zero return means the profiler is unavailable. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static int32 BeginPortraitStats();

    /** Set one positive observation ID per game frame. All counters are editor-wide. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static bool MarkPortraitFrame(int32 Session, int32 Sample);

    /** Stop only the caller's profiler and return a bounded JSON array of completed frames. */
    UFUNCTION(BlueprintCallable, Category = "Create MetaHuman|Texture Test")
    static FString EndPortraitStats(int32 Session);

    static void ReleaseProfiler();
};
