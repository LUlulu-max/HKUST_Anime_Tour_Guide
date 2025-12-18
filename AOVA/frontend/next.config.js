/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  swcMinify: true,
  images: {
    domains: ['localhost'],
  },
  // 优化移动端体验
  experimental: {
    optimizeCss: true,
  },
}

module.exports = nextConfig







