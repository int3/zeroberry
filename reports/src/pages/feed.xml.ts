import rss from "@astrojs/rss";
import { SITE_URL, getPublishedReports } from "../data/reports";

export function GET() {
  const published = getPublishedReports();
  return rss({
    title: "Zeroberry Technical Reports",
    description:
      "Technical reports on building Zeroberry, a zero-prior neural crossword engine trained from pure self-play.",
    site: `${SITE_URL}/reports/`,
    items: published.map((report) => ({
      title: report.title,
      pubDate: new Date(`${report.isoDate}T00:00:00Z`),
      description: report.description,
      link: `/reports/${report.slug}/`,
    })),
    customData: "<language>en-us</language>",
  });
}
