#include "CreateMHTextureProbe.h"

#include "Dom/JsonObject.h"
#include "DynamicRHI.h"
#include "Engine/Texture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "HAL/PlatformTime.h"
#include "IO/IoHash.h"
#include "String/BytesToHex.h"
#include "MaterialShared.h"
#include "Materials/MaterialInterface.h"
#include "Materials/MaterialRenderProxy.h"
#include "RenderingThread.h"
#include "Misc/App.h"
#include "Misc/ScopeLock.h"
#include "Serialization/JsonSerializer.h"
#include "Stats/StatsData.h"
#include "TextureCompiler.h"
#include "VirtualTexturing.h"

namespace MakerProbe
{
    static FString Encode(const TSharedRef<FJsonObject>& Object)
    {
        FString Text;
        const auto Writer = TJsonWriterFactory<>::Create(&Text);
        FJsonSerializer::Serialize(Object, Writer);
        return Text;
    }

#if STATS
    DECLARE_STATS_GROUP(TEXT("Portrait Samples"), STATGROUP_MakerSamples, STATCAT_Advanced);
    DECLARE_DWORD_COUNTER_STAT(TEXT("Sample"), STAT_MakerSample, STATGROUP_MakerSamples);

    struct FFilter final : public IItemFilter
    {
        bool Keep(const FStatMessage& Item) override
        {
            static const FName Stream(TEXT("STATGROUP_VirtualTexturing"));
            static const FName Memory(TEXT("STATGROUP_VirtualTextureMemory"));
            static const FName Marker(TEXT("STATGROUP_MakerSamples"));
            const FName Group = Item.NameAndInfo.GetGroupName();
            return Group == Stream || Group == Memory || Group == Marker;
        }
    };

    struct FSession
    {
        int32 ID = 0;
        uint64 LastFrame = MAX_uint64;
        TMap<int32, TSharedPtr<FJsonObject>> Timings;
        TArray<TSharedPtr<FJsonValue>> Counters;
        FCriticalSection Guard;
        FDelegateHandle Subscription;

        void OnFrame(int64 Frame)
        {
            FFilter Filter;
            TArray<FStatMessage> Stats;
            FStatsThreadState::GetLocalState().GetInclusiveAggregateStackStats(Frame, Stats, &Filter, true);
            auto Row = MakeShared<FJsonObject>();
            for (const FStatMessage& Message : Stats)
            {
                if (Message.NameAndInfo.GetField<EStatDataType>() != EStatDataType::ST_int64 ||
                    Message.NameAndInfo.GetFlag(EStatMetaFlags::IsCycle)) continue;
                Row->SetNumberField(Message.NameAndInfo.GetShortName().ToString(),
                                    static_cast<double>(Message.GetValue_int64()));
            }
            if (!Row->HasField(TEXT("STAT_MakerSample"))) return;
            Row->SetNumberField(TEXT("stats_frame"), static_cast<double>(Frame));
            FScopeLock Lock(&Guard);
            if (Counters.Num() < 2048) Counters.Add(MakeShared<FJsonValueObject>(Row));
        }
    };

    static int32 Serial = 0;
    static TSharedPtr<FSession, ESPMode::ThreadSafe> Current;
#endif
}

int32 UCreateMHTextureProbe::BeginPortraitStats()
{
#if STATS
    using namespace MakerProbe;
    if (!IsInGameThread() || Current.IsValid() || IsEngineExitRequested()) return 0;
    if (Serial == MAX_int32) Serial = 0;
    Current = MakeShared<FSession, ESPMode::ThreadSafe>();
    Current->ID = ++Serial;
    Current->Subscription = FStatsThreadState::GetLocalState().NewFrameDelegate.AddSP(
        Current.ToSharedRef(), &FSession::OnFrame);
    StatsPrimaryEnableAdd();
    return Current->ID;
#else
    return 0;
#endif
}

bool UCreateMHTextureProbe::MarkPortraitFrame(int32 Session, int32 Sample)
{
#if STATS
    using namespace MakerProbe;
    if (!IsInGameThread() || !Current.IsValid() || Current->ID != Session ||
        Sample <= 0 || Current->Timings.Num() >= 2048 || Current->Timings.Contains(Sample) ||
        Current->LastFrame == GFrameCounter) return false;

    Current->LastFrame = GFrameCounter;
    SET_DWORD_STAT(STAT_MakerSample, Sample);
    auto Row = MakeShared<FJsonObject>();
    Row->SetNumberField(TEXT("frame"), static_cast<double>(GFrameCounter));
    Row->SetNumberField(TEXT("delta_ms"), FApp::GetDeltaTime() * 1000.);
    const uint32 Cycles = RHIGetGPUFrameCycles();
    if (Cycles) Row->SetNumberField(TEXT("gpu_ms"), FPlatformTime::ToMilliseconds(Cycles));
    Current->Timings.Add(Sample, Row);
    return true;
#else
    return false;
#endif
}

void UCreateMHTextureProbe::ReleaseProfiler()
{
#if STATS
    using namespace MakerProbe;
    if (Current.IsValid())
    {
        FStatsThreadState::GetLocalState().NewFrameDelegate.Remove(Current->Subscription);
        StatsPrimaryEnableSubtract();
        Current.Reset();
    }
#endif
}

FString UCreateMHTextureProbe::EndPortraitStats(int32 Session)
{
#if STATS
    using namespace MakerProbe;
    if (!IsInGameThread() || !Current.IsValid() || Current->ID != Session) return {};
    auto Completed = Current.ToSharedRef();
    ReleaseProfiler();
    auto Result = MakeShared<FJsonObject>();
    auto Samples = MakeShared<FJsonObject>();
    for (const auto& Pair : Completed->Timings)
        Samples->SetObjectField(FString::FromInt(Pair.Key), Pair.Value);
    Result->SetObjectField(TEXT("samples"), Samples);
    {
        FScopeLock Lock(&Completed->Guard);
        Result->SetArrayField(TEXT("counters"), Completed->Counters);
    }
    return Encode(Result);
#else
    return {};
#endif
}

namespace MakerProbe
{
    static bool ActualMaterial(UMaterialInterface* Material, FJsonObject* Detail)
    {
        if (!IsInGameThread() || !IsValid(Material) || !FApp::CanEverRender()) return false;
        const FMaterialRenderProxy* Proxy = Material->GetRenderProxy();
        if (!Proxy) return false;

        struct FSelection
        {
            bool Checked = false;
            bool Same = false;
            bool Fallback = true;
            bool Complete = false;
            bool Valid = false;
            bool ShaderMap = false;
            bool Active = false;
        };
        FSelection Result;
        const ERHIFeatureLevel::Type Level = GMaxRHIFeatureLevel;
        ENQUEUE_RENDER_COMMAND(MakerCheckPortraitShader)(
            [Proxy, Level, &Result](FRHICommandListImmediate&)
            {
                const FMaterialRenderProxy* Fallback = nullptr;
                const FMaterial* Active = Proxy->GetMaterialNoFallback(Level);
                const FMaterial& Drawn = Proxy->GetMaterialWithFallback(Level, Fallback);
                Result.Checked = true;
                Result.Same = &Drawn == Active;
                Result.Fallback = Fallback && Fallback != Proxy;
                Result.Active = Active != nullptr;
                Result.Complete = Active && Active->IsRenderingThreadShaderMapComplete();
                const FMaterialShaderMap* Map = Active ? Active->GetRenderingThreadShaderMap() : nullptr;
                Result.ShaderMap = Map != nullptr;
                Result.Valid = Map && Map->IsValidForRendering();
            });
        FlushRenderingCommands();
        if (Detail)
        {
            Detail->SetBoolField(TEXT("checked"), Result.Checked);
            Detail->SetBoolField(TEXT("same"), Result.Same);
            Detail->SetBoolField(TEXT("fallback"), Result.Fallback);
            Detail->SetBoolField(TEXT("active"), Result.Active);
            Detail->SetBoolField(TEXT("complete"), Result.Complete);
            Detail->SetBoolField(TEXT("shader_map"), Result.ShaderMap);
            Detail->SetBoolField(TEXT("frozen_content"), Result.Valid);
            Detail->SetNumberField(TEXT("feature_level"), int32(Level));
        }
        // Match the native draw path. Editor shader maps can be live and unfrozen.
        return Result.Checked && Result.Active && Result.Same && !Result.Fallback &&
               Result.Complete && Result.ShaderMap;
    }
}

bool UCreateMHTextureProbe::PortraitMaterialReady(UMaterialInterface* Material)
{
    return MakerProbe::ActualMaterial(Material, nullptr);
}

FString UCreateMHTextureProbe::ReadPortraitMaterial(UMaterialInterface* Material)
{
    auto Detail = MakeShared<FJsonObject>();
    Detail->SetBoolField(TEXT("game_thread"), IsInGameThread());
    Detail->SetBoolField(TEXT("can_render"), FApp::CanEverRender());
    Detail->SetBoolField(TEXT("ready"), MakerProbe::ActualMaterial(Material, &Detail.Get()));
    return MakerProbe::Encode(Detail);
}

UTexture2D* UCreateMHTextureProbe::PortraitMipChart(int32 Size, bool bVirtual, int32 FixedLevel)
{
    if (!IsInGameThread() || Size < 128 || Size > 4096 || !FMath::IsPowerOfTwo(Size))
        return nullptr;
    const int32 Count = FMath::FloorLog2(Size) + 1;
    if (FixedLevel < -1 || FixedLevel >= Count) return nullptr;

    // Linear grey fractions encoded as sRGB. Independent constant chains measure
    // both endpoints through the identical material graph and camera.
    TArray<FColor> Data;
    Data.Reserve(Size * Size * 2);
    for (int32 Index = 0; Index < Count; ++Index)
    {
        const int32 Width = Size >> Index;
        const float Value = float(FixedLevel < 0 ? Index : FixedLevel) / float(Count - 1);
        const FColor Colour = FLinearColor(Value, Value, Value, 1.f).ToFColorSRGB();
        const int32 Start = Data.AddUninitialized(Width * Width);
        for (int32 Pixel = Start; Pixel < Data.Num(); ++Pixel) Data[Pixel] = Colour;
    }
    UTexture2D* Chart = NewObject<UTexture2D>(GetTransientPackage(), NAME_None, RF_Transient);
    Chart->PreEditChange(nullptr);
    Chart->Source.Init(Size, Size, 1, Count, TSF_BGRA8, reinterpret_cast<const uint8*>(Data.GetData()));
    Chart->SRGB = true;
    Chart->CompressionSettings = TC_Default;
    Chart->LODGroup = TEXTUREGROUP_Character;
    Chart->MipGenSettings = TMGS_LeaveExistingMips;
    Chart->NeverStream = !bVirtual;
    Chart->VirtualTextureStreaming = bVirtual;
    Chart->PostEditChange();
    UTexture* WaitFor[] = { Chart };
    FTextureCompilingManager::Get().FinishCompilation(WaitFor);
    return Chart->IsCurrentlyVirtualTextured() == bVirtual && Chart->GetNumMips() == Count ? Chart : nullptr;
}

UTexture2D* UCreateMHTextureProbe::FreezePortraitTexture(UTexture* Source, UTexture2D* Sampler, bool bVirtual)
{
    if (!IsInGameThread() || !IsValid(Source) || !IsValid(Sampler)) return nullptr;
    UTexture2D* Frozen = nullptr;
    if (auto* Target = Cast<UTextureRenderTarget2D>(Source))
    {
        if (Target->SizeX <= 0 || Target->SizeY <= 0 || Target->SizeX > 8192 || Target->SizeY > 8192)
            return nullptr;
        const FName Name = MakeUniqueObjectName(GetTransientPackage(), UTexture2D::StaticClass(), TEXT("PortraitSnapshot"));
        Frozen = Cast<UTexture2D>(Target->ConstructTexture(GetTransientPackage(), Name.ToString(),
            RF_Transient, static_cast<EConstructTextureFlags>(
                CTF_AllowMips | CTF_SkipPostEdit | CTF_Compress | (Sampler->SRGB ? CTF_SRGB : 0u))));
    }
    else if (auto* Asset = Cast<UTexture2D>(Source))
    {
        if (!Asset->Source.IsValid() || Asset->Source.GetNumLayers() != 1 ||
            Asset->Source.GetNumBlocks() != 1 || Asset->Source.GetSizeX() > 8192 ||
            Asset->Source.GetSizeY() > 8192) return nullptr;
        TArray64<uint8> Bytes;
        if (!Asset->Source.GetMipData(Bytes, 0) || Bytes.IsEmpty()) return nullptr;
        Frozen = NewObject<UTexture2D>(GetTransientPackage(), NAME_None, RF_Transient);
        Frozen->Source.Init(Asset->Source.GetSizeX(), Asset->Source.GetSizeY(), 1, 1,
                            Asset->Source.GetFormat(), Bytes.GetData());
    }
    if (!Frozen || !Frozen->Source.IsValid()) return nullptr;
    // Both branches get identical source pixels, sampler semantics and mip generation.
    // The test freezes one state of dynamic portrait paint. It never writes to the original.
    Frozen->PreEditChange(nullptr);
    Frozen->CompressionSettings = Sampler->CompressionSettings;
    Frozen->SRGB = Sampler->SRGB;
    Frozen->LODGroup = TEXTUREGROUP_Character;
    Frozen->LODBias = 0;
    Frozen->MipGenSettings = TMGS_SimpleAverage;
    Frozen->AddressX = Sampler->AddressX;
    Frozen->AddressY = Sampler->AddressY;
    Frozen->NeverStream = !bVirtual;
    Frozen->VirtualTextureStreaming = bVirtual;
    Frozen->PostEditChange();
    UTexture* WaitFor[] = { Frozen };
    FTextureCompilingManager::Get().FinishCompilation(WaitFor);
    return Frozen->IsCurrentlyVirtualTextured() == bVirtual ? Frozen : nullptr;
}

FString UCreateMHTextureProbe::ReadPortraitTexture(UTexture2D* Texture)
{
    if (!IsInGameThread() || !IsValid(Texture) || !Texture->Source.IsValid() ||
        Texture->Source.GetSizeX() > 8192 || Texture->Source.GetSizeY() > 8192) return {};
    UTexture* WaitFor[] = { Texture };
    FTextureCompilingManager::Get().FinishCompilation(WaitFor);
    auto View = MakeShared<FJsonObject>();
    const bool bVirtual = Texture->IsCurrentlyVirtualTextured();
    View->SetBoolField(TEXT("virtual"), bVirtual);
    View->SetNumberField(TEXT("width"), Texture->GetSizeX());
    View->SetNumberField(TEXT("height"), Texture->GetSizeY());
    View->SetNumberField(TEXT("pixel_format"), int32(Texture->GetPixelFormat()));
    View->SetNumberField(TEXT("compression"), int32(Texture->CompressionSettings.GetValue()));
    View->SetBoolField(TEXT("srgb"), Texture->SRGB);
    TArray64<uint8> Pixels;
    if (!Texture->Source.GetMipData(Pixels, 0) || Pixels.IsEmpty()) return {};
    const FIoHash Digest = FIoHash::HashBuffer(Pixels.GetData(), Pixels.Num());
    View->SetStringField(TEXT("source"), BytesToHex(Digest.GetBytes(), sizeof(Digest.GetBytes())));
    View->SetNumberField(TEXT("source_format"), int32(Texture->Source.GetFormat()));
    View->SetNumberField(TEXT("mips"), Texture->GetNumMips());
    if (!bVirtual)
    {
        const int32 Resident = Texture->GetNumResidentMips();
        View->SetNumberField(TEXT("resident"), Resident);
        if (Resident > 0) View->SetNumberField(TEXT("bytes"), Texture->CalcTextureMemorySize(Resident));
    }
    return MakerProbe::Encode(View);
}
