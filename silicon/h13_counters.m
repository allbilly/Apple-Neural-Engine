// Physical M1, private API (26C62). Only use with the dense FP16 MIL
// projection and MUL controls described in macos-run.md.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

@interface NSObject (ANEProbe)
+ (id)sharedConnection;
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (BOOL)compileModel:(id)m options:(id)o qos:(unsigned)q error:(NSError **)e;
- (BOOL)loadModel:(id)m options:(id)o qos:(unsigned)q error:(NSError **)e;
- (BOOL)unloadModel:(id)m options:(id)o qos:(unsigned)q error:(NSError **)e;
- (BOOL)evaluateWithModel:(id)m options:(id)o request:(id)r qos:(unsigned)q error:(NSError **)e;
- (unsigned)perfStatsMask;
- (NSDictionary *)modelAttributes;
+ (id)objectWithIOSurface:(IOSurfaceRef)s;
+ (id)objectWithIOSurface:(id)s statType:(NSInteger)t;
+ (id)requestWithInputs:(id)i inputIndices:(id)ii outputs:(id)o outputIndices:(id)oi
              perfStats:(id)p procedureIndex:(id)n;
- (id)perfStats;
- (NSData *)perfCounterData;
- (NSData *)pStatsRawData;
- (uint64_t)hwExecutionTime;
- (NSDictionary *)performanceCounters;
@end

static id surface(NSUInteger size, NSData *input, NSMutableArray *keep) {
    NSDictionary *props = @{(id)kIOSurfaceAllocSize: @(size)};
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!s || IOSurfaceLock(s, 0, NULL)) exit(2);
    if (input) memcpy(IOSurfaceGetBaseAddress(s), input.bytes, size);
    else memset(IOSurfaceGetBaseAddress(s), 0, size);
    IOSurfaceUnlock(s, 0, NULL);
    [keep addObject:CFBridgingRelease(s)];
    return [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:s];
}

static NSDictionary *prepare(id model, NSString *root) {
    NSDictionary *attrs = [model modelAttributes];
    NSDictionary *desc = attrs[@"ANEFModelDescription"];
    NSDictionary *proc = [desc[@"ANEFModelProcedures"] firstObject];
    NSDictionary *net = [attrs[@"NetworkStatusList"] firstObject];
    NSMutableArray *keep = [NSMutableArray array], *inputs = [NSMutableArray array];
    for (NSDictionary *port in net[@"LiveInputList"]) {
        NSString *file = [NSString stringWithFormat:@"input%lu.bin", (unsigned long)inputs.count];
        NSData *x = [NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:file]];
        if (!x.length || x.length != [port[@"BatchStride"] unsignedIntegerValue]) return nil;
        [inputs addObject:surface(x.length, x, keep)];
    }
    NSUInteger bytes = [[net[@"LiveOutputList"] firstObject][@"BatchStride"] unsignedIntegerValue];
    if (!bytes || !inputs.count || [net[@"LiveOutputList"] count] != 1) return nil;
    id out = surface(bytes, nil, keep);
    IOSurfaceRef result = (__bridge IOSurfaceRef)keep.lastObject;
    id stats = [NSClassFromString(@"_ANEPerformanceStatsIOSurface")
        objectWithIOSurface:surface(1048576, nil, keep) statType:0];
    id request = [NSClassFromString(@"_ANERequest") requestWithInputs:inputs
        inputIndices:proc[@"ANEFModelInputSymbolIndexArray"] outputs:@[out]
        outputIndices:proc[@"ANEFModelOutputSymbolIndexArray"] perfStats:@[stats]
        procedureIndex:proc[@"ANEFModelProcedureID"]];
    if (!request) return nil;
    return @{@"model":model, @"request":request, @"keep":keep, @"out":(__bridge id)result,
             @"bytes":@(bytes), @"expected":[NSData dataWithContentsOfFile:
                 [root stringByAppendingPathComponent:@"expected.bin"]] ?: [NSData data]};
}

static int run(id client, NSString *root, unsigned mask, NSDictionary *plan,
               NSMutableArray *loaded, NSError **error) {
    NSDictionary *opts = @{@"kANEFModelType": @"kANEFModelMIL",
                           @"kANEFPerformanceStatsMask": @(mask),
                           @"kANEFModelIdentityStrKey": @"h13_counters"};
    NSDictionary *eval = @{@"kANEFPerformanceStatsMask": @(mask),
                           @"kANEFDisableIOFencesUseSharedEventsKey": @0};
    NSMutableDictionary *jobs = [NSMutableDictionary dictionary];
    NSMutableDictionary *attributes = [NSMutableDictionary dictionary];
    NSArray *names = plan ? plan[@"models"] : @[@"."];
    if (!names.count) return 2;
    for (NSString *name in names) {
        NSString *path = plan ? [root stringByAppendingPathComponent:name] : root;
        id model = [NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:path] key:@"net"];
        if (![client compileModel:model options:opts qos:25 error:error] ||
            ![client loadModel:model options:opts qos:25 error:error]) return 1;
        [loaded addObject:model];
        NSDictionary *job = prepare(model, path);
        if (!job || (plan && [job[@"expected"] length] != [job[@"bytes"] unsignedIntegerValue])) return 2;
        jobs[name] = job;
        if (plan) attributes[name] = [model modelAttributes];
    }
    NSMutableArray *rows = [NSMutableArray array];
    NSArray *calls = plan[@"calls"];
    if (plan && !calls.count) return 2;
    for (NSUInteger i = 0; i < (plan ? calls.count : 10); ++i) @autoreleasepool {
        NSArray *parts = plan ? calls[i][@"parts"] : names;
        if ([calls[i][@"idle"] boolValue]) usleep(20000);
        uint64_t starts[4], ends[4];
        if (!parts.count || parts.count > 4) return 2;
        NSUInteger n = 0;
        for (NSString *name in parts) {
            NSDictionary *job = jobs[name];
            if (!job) return 2;
            id model = job[@"model"], request = job[@"request"];
            starts[n] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (![client evaluateWithModel:model options:eval request:request qos:25 error:error]) return 1;
            ends[n++] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        }
        // Each split has distinct requests and output surfaces. Verify all
        // slices after the last dispatch, outside the whole-call interval.
        n = 0;
        for (NSString *name in parts) {
            NSDictionary *job = jobs[name];
            IOSurfaceRef result = (__bridge IOSurfaceRef)job[@"out"];
            if (IOSurfaceLock(result, kIOSurfaceLockReadOnly, NULL)) return 2;
            NSData *data = [NSData dataWithBytes:IOSurfaceGetBaseAddress(result)
                                         length:[job[@"bytes"] unsignedIntegerValue]];
            IOSurfaceUnlock(result, kIOSurfaceLockReadOnly, NULL);
            if (plan && ![data isEqual:job[@"expected"]]) {
                NSLog(@"Mismatch at call %lu, %@", (unsigned long)i, name);
                return 2;
            }
            if (!plan && i == 9 && ![data writeToFile:[root stringByAppendingPathComponent:@"result.bin"]
                                          atomically:YES]) return 2;
            id p = [job[@"request"] perfStats];
            [rows addObject:@{@"call":@(i), @"name":name, @"start_ns":@(starts[n]),
                              @"end_ns":@(ends[n]), @"counter_bytes": @([p perfCounterData].length),
                              @"raw_bytes": @([p pStatsRawData].length),
                              @"hw_time": p ? @([p hwExecutionTime]) : NSNull.null,
                              @"counters": [p performanceCounters] ?: @{}}];
            n++;
        }
    }
    NSDictionary *report = @{@"mask": @(mask), @"client_mask": @([loaded.firstObject perfStatsMask]),
                             @"samples": rows, @"attributes":attributes};
    NSData *json = [NSJSONSerialization dataWithJSONObject:report options:0 error:error];
    return !json || fwrite(json.bytes, 1, json.length, stdout) != json.length;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if ((argc != 3 && argc != 4) || !dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) return 2;
        NSString *root = @(argv[1]);
        unsigned mask = (unsigned)strtoul(argv[2], NULL, 0);
        id client = [NSClassFromString(@"_ANEClient") sharedConnection];
        NSError *error = nil;
        NSDictionary *plan = nil;
        if (argc == 4) {
            NSData *data = [NSData dataWithContentsOfFile:@(argv[3])];
            if (!data || !(plan = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error])) return 2;
        }
        NSMutableArray *loaded = [NSMutableArray array];
        int rc = run(client, root, mask, plan, loaded, &error);
        for (id model in loaded.reverseObjectEnumerator)
            if (![client unloadModel:model options:@{} qos:25 error:NULL]) rc = 1;
        if (rc) NSLog(@"%@", error ?: @"Check MIL and input files");
        return rc;
    }
}
