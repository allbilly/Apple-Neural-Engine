// Offline H13 compiler only. Preserve the completion dictionary separately
// from any compiler-created status file; the loader must check its schema.
#import <Foundation/Foundation.h>
#include <cstdio>
#include <unistd.h>

extern "C" int ANECCompile(NSDictionary *, NSDictionary *,
                           void (^)(unsigned int, NSDictionary *));

static void saveCallback(NSDictionary *info, NSString *out) {
    if (![info isKindOfClass:[NSDictionary class]]) {
        std::fprintf(stderr, "callback: no dictionary\n");
        return;
    }
    std::fprintf(stderr, "callback keys: %s\n", info.allKeys.description.UTF8String);
    NSMutableDictionary *safe = [NSMutableDictionary dictionary];
    for (id key in info) {
        if ([key isKindOfClass:[NSString class]] &&
            [NSPropertyListSerialization propertyList:info[key]
                                     isValidForFormat:NSPropertyListBinaryFormat_v1_0])
            safe[key] = info[key];
    }
    NSError *error = nil;
    NSData *data = [NSPropertyListSerialization dataWithPropertyList:safe
                          format:NSPropertyListBinaryFormat_v1_0 options:0 error:&error];
    NSString *file = [out stringByAppendingPathComponent:@"model.hwx.callback.plist"];
    if (!data || ![data writeToFile:file options:NSDataWritingAtomic error:&error])
        std::fprintf(stderr, "callback serialization failed: %s\n", error.description.UTF8String);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if ((argc != 4 && argc != 5) ||
            ![[NSString stringWithUTF8String:argv[3]] isEqualToString:@"h13"])
            return 2;
        BOOL debug = argc == 5;
        if (debug && ![[NSString stringWithUTF8String:argv[4]] isEqualToString:@"debug"])
            return 2;
        NSString *root = [NSString stringWithFormat:@"%s/", argv[1]];
        NSString *out = [NSString stringWithFormat:@"%s/", argv[2]];
        NSFileManager *fs = NSFileManager.defaultManager;
        for (NSString *file in @[@"model.mil", @"weights.bin"])
            if (![fs isReadableFileAtPath:[root stringByAppendingPathComponent:file]]) return 2;
        if (![fs createDirectoryAtPath:out withIntermediateDirectories:YES attributes:nil error:nullptr])
            return 2;
        NSDictionary *network = @{@"NetworkSourcePath":root, @"NetworkSourceFileName":@"model.mil"};
        NSMutableDictionary *options =
            [@{@"InputNetworks":@[network], @"OutputFilePath":out,
               @"OutputFileName":@"model.hwx"} mutableCopy];
        NSMutableDictionary *flags =
            [@{@"TargetArchitecture":@"h13"} mutableCopy];
        if (debug) {
            // Ask ANECompiler for its debug payload; __DEBUG,__debug_info is what
            // the runtime's stats-buffer sizing reads. These are compiler flags,
            // so they belong in the second ANECCompile dictionary.
            flags[@"CompileANEProgramForDebugging"] = @YES;
            flags[@"DebugMask"] = @0x7fffffff;
        }
        __block unsigned int status = 0;
        int rc = ANECCompile(options, flags,
            ^(unsigned int code, NSDictionary *info) {
                status = code;
                std::fprintf(stderr, "callback_status=%u\n", code);
                saveCallback(info, out);
            });
        if (rc || status) return 1;
        NSString *file = [out stringByAppendingPathComponent:@"model.hwx"];
        for (int attempt = 0; attempt < 600; ++attempt) {
            if ([[fs attributesOfItemAtPath:file error:nullptr] fileSize]) return 0;
            usleep(100000);
        }
        return 1;
    }
}
