// Read-only whole-engine sampling. Keep raw deltas: channels need not be scalars.
#import <Foundation/Foundation.h>

extern NSDictionary *IOReportCopyAllChannels(uint64_t, uint64_t);
extern NSString *IOReportChannelGetGroup(NSDictionary *);
extern NSString *IOReportChannelGetSubGroup(NSDictionary *);
extern NSString *IOReportChannelGetChannelName(NSDictionary *);
extern NSString *IOReportChannelGetUnitLabel(NSDictionary *);
extern int IOReportChannelGetFormat(NSDictionary *);
extern int64_t IOReportSimpleGetIntegerValue(NSDictionary *, int);
extern int IOReportStateGetCount(NSDictionary *);
extern NSString *IOReportStateGetNameForIndex(NSDictionary *, int);
extern int64_t IOReportStateGetResidency(NSDictionary *, int);
extern id IOReportCreateSubscription(void *, NSMutableDictionary *,
                                     NSDictionary **, uint64_t, void *);
extern NSDictionary *IOReportCreateSamples(id, NSDictionary *, void *);
extern NSDictionary *IOReportCreateSamplesDelta(NSDictionary *, NSDictionary *, void *);

static NSMutableDictionary *channels;
static id subscription;
static NSDictionary *before;

static NSString *label(NSDictionary *item) {
    return [NSString stringWithFormat:@"%@ / %@ / %@ / %@",
            IOReportChannelGetGroup(item), IOReportChannelGetSubGroup(item),
            IOReportChannelGetChannelName(item), IOReportChannelGetUnitLabel(item)];
}

int h13_inventory(const char *path) {
    @autoreleasepool {
        channels = [IOReportCopyAllChannels(0, 0) mutableCopy];
        NSMutableArray *selected = [NSMutableArray array];
        NSMutableArray *labels = [NSMutableArray array];
        for (NSDictionary *item in channels[@"IOReportChannels"]) {
            NSString *name = label(item);
            [labels addObject:name];
            if ([name rangeOfString:@"(?i)(\\bANE|neural|DRAM|DCS)"
                            options:NSRegularExpressionSearch].location != NSNotFound)
                [selected addObject:item];
        }
        if (!labels.count || ![labels writeToFile:@(path) atomically:YES]) return -1;
        channels[@"IOReportChannels"] = selected;
        return (int)selected.count;
    }
}

int h13_begin(void) {
    @autoreleasepool {
        if (!subscription) {
            NSDictionary *accepted = nil;
            subscription = IOReportCreateSubscription(NULL, channels, &accepted, 0, NULL);
            if (!subscription || !accepted) return 0;
        }
        before = IOReportCreateSamples(subscription, channels, NULL);
        return before != nil;
    }
}

int h13_end(const char *path) {
    @autoreleasepool {
        NSDictionary *after = IOReportCreateSamples(subscription, channels, NULL);
        if (!before || !after) return 0;
        NSDictionary *delta = IOReportCreateSamplesDelta(before, after, NULL);
        before = nil;
        NSMutableArray *rows = [NSMutableArray array];
        for (NSDictionary *item in delta[@"IOReportChannels"]) {
            int format = IOReportChannelGetFormat(item);
            NSMutableDictionary *row = [@{@"label": label(item), @"format": @(format),
                                           @"raw": item} mutableCopy];
            // XNU IOReportTypes.h: simple and state formats respectively.
            if (format == 1) row[@"value"] = @(IOReportSimpleGetIntegerValue(item, 0));
            if (format == 2) {
                NSMutableArray *states = [NSMutableArray array];
                for (int i = 0; i < IOReportStateGetCount(item); ++i)
                    [states addObject:@{@"name": IOReportStateGetNameForIndex(item, i) ?: @"",
                                        @"residency": @(IOReportStateGetResidency(item, i))}];
                row[@"states"] = states;
            }
            [rows addObject:row];
        }
        return rows.count && [rows writeToFile:@(path) atomically:YES];
    }
}
